"""
DPO + variants runner — DPO, IPO, KTO, ORPO via HuggingFace TRL.

The 2026 alignment landscape is a *family* of preference optimization losses,
not a single algorithm. They share most of the training loop and differ in:

  - Loss function — how to weigh chosen vs rejected.
  - Data schema — paired (DPO/IPO/ORPO/SimPO) vs binary (KTO).
  - Need for SFT first — DPO/KTO/IPO/SimPO yes; ORPO no.
  - Need for reference model — DPO/IPO/KTO/ORPO yes; SimPO no.

This wrapper exposes one entry point — `run_preference_training()` — that picks
the right TRL trainer based on the `algorithm` arg.
"""

from __future__ import annotations

import inspect
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class DPOArtifact:
    output_dir: str
    algorithm: str
    base_model_id: str
    metrics: Dict[str, Any]


def _tokenizer_kwarg(trainer_cls) -> str:
    """TRL renamed `tokenizer=` -> `processing_class=` in v0.13."""
    params = inspect.signature(trainer_cls.__init__).parameters
    return "processing_class" if "processing_class" in params else "tokenizer"


def _make_lora(model, *, r: int = 8, alpha: int = 16):
    """Wrap the base model in a tiny LoRA adapter so DPO fits in laptop RAM."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        print("peft not installed -- full-parameter training (will be slow)")
        return model

    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    return get_peft_model(model, cfg)


def _resolve_trainer(algorithm: str):
    """Pick the right TRL trainer + config classes for the chosen algorithm."""
    algo = algorithm.lower()
    import trl

    def _try(*names):
        for name in names:
            mod = trl
            for part in name.split("."):
                mod = getattr(mod, part, None)
                if mod is None:
                    break
            if mod is not None:
                return mod
        return None

    if algo == "dpo":
        return trl.DPOTrainer, trl.DPOConfig
    if algo == "ipo":
        return trl.DPOTrainer, trl.DPOConfig
    if algo == "kto":
        Trainer = _try("KTOTrainer", "experimental.kto.KTOTrainer", "experimental.KTOTrainer")
        Config  = _try("KTOConfig",  "experimental.kto.KTOConfig",  "experimental.KTOConfig")
        if Trainer is None:
            raise RuntimeError("KTOTrainer unavailable -- pip install -U 'trl>=0.16'")
        return Trainer, Config
    if algo == "orpo":
        Trainer = _try("ORPOTrainer", "experimental.orpo.ORPOTrainer", "experimental.ORPOTrainer")
        Config  = _try("ORPOConfig",  "experimental.orpo.ORPOConfig",  "experimental.ORPOConfig")
        if Trainer is None:
            raise RuntimeError("ORPOTrainer unavailable -- pip install -U 'trl>=0.16'")
        return Trainer, Config
    raise ValueError(f"Unknown algorithm '{algorithm}'. Try: dpo, ipo, kto, orpo")


def run_preference_training(
    base_model_id: str,
    train_pairs: List[Dict[str, Any]],
    output_dir: str,
    *,
    algorithm: str = "dpo",
    max_steps: int = 30,
    batch_size: int = 1,
    learning_rate: float = 5e-5,
    beta: float = 0.1,
    max_length: int = 256,
    max_prompt_length: int = 128,
    use_lora: bool = True,
) -> DPOArtifact:
    """Train a Qwen-class model with DPO / IPO / KTO / ORPO via TRL."""
    try:
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise RuntimeError(f"HF transformers/datasets missing: {e}")

    Trainer, Config = _resolve_trainer(algorithm)

    print(f"Loading {base_model_id} ...")
    tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model_id, trust_remote_code=True)
    model.config.use_cache = False

    # PEFT integration: pass `peft_config=` to the trainer instead of pre-wrapping
    # the model. Pre-wrapped PEFT models hit "FloatTensor for embedding indices"
    # bugs in TRL DPOTrainer when lengths vary (UltraFeedback issue, May 2026).
    peft_config_obj = None
    if use_lora:
        try:
            from peft import LoraConfig
            peft_config_obj = LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.05,
                bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "v_proj"],
            )
        except ImportError:
            print("peft not installed -- full-parameter training (will be slow)")

    ds = Dataset.from_list(train_pairs)
    print(f"{algorithm.upper()} training set: {len(ds)} rows")

    cfg_kwargs: Dict[str, Any] = dict(
        output_dir=output_dir,
        num_train_epochs=1,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=1,
        learning_rate=learning_rate,
        logging_steps=max(1, max_steps // 5),
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        bf16=False,
        fp16=False,
    )
    sig = inspect.signature(Config.__init__).parameters
    if "max_length" in sig:        cfg_kwargs["max_length"] = max_length
    if "max_prompt_length" in sig: cfg_kwargs["max_prompt_length"] = max_prompt_length
    if "beta" in sig:              cfg_kwargs["beta"] = beta
    if algorithm.lower() == "ipo" and "loss_type" in sig:
        cfg_kwargs["loss_type"] = "ipo"
    # Force CPU on Apple Silicon -- MPS + TRL + PEFT has device-mismatch bugs
    if "use_cpu" in sig:           cfg_kwargs["use_cpu"] = True
    elif "no_cuda" in sig:         cfg_kwargs["no_cuda"] = True

    cfg = Config(**cfg_kwargs)

    tok_key = _tokenizer_kwarg(Trainer)
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": cfg,
        "train_dataset": ds,
        tok_key: tok,
    }
    trainer_sig = inspect.signature(Trainer.__init__).parameters
    if "ref_model" in trainer_sig and algorithm.lower() != "orpo":
        trainer_kwargs["ref_model"] = None
    if peft_config_obj is not None and "peft_config" in trainer_sig:
        trainer_kwargs["peft_config"] = peft_config_obj
        print(f"Using LoRA via peft_config= (avoids TRL+pre-wrapped-PEFT dtype bug)")
    elif peft_config_obj is not None:
        # Trainer doesn't accept peft_config -- fall back to manual wrap
        from peft import get_peft_model
        trainer_kwargs["model"] = get_peft_model(model, peft_config_obj)

    print(f"Training with {Trainer.__name__} -- {max_steps} steps, beta={beta}, lr={learning_rate}")
    trainer = Trainer(**trainer_kwargs)
    trainer.train()

    os.makedirs(output_dir, exist_ok=True)
    try:
        trainer.save_model(output_dir)
    except Exception as e:
        print(f"save_model failed: {e}")

    history = trainer.state.log_history if hasattr(trainer, "state") else []
    metrics = {
        "loss_curve":   [h["loss"]         for h in history if "loss" in h],
        "rewards_chosen":   [h.get("rewards/chosen")   for h in history if "rewards/chosen"   in h],
        "rewards_rejected": [h.get("rewards/rejected") for h in history if "rewards/rejected" in h],
        "rewards_margins":  [h.get("rewards/margins")  for h in history if "rewards/margins"  in h],
    }

    return DPOArtifact(
        output_dir=output_dir,
        algorithm=algorithm,
        base_model_id=base_model_id,
        metrics=metrics,
    )


def generate_with_adapter(
    base_model_id: str,
    adapter_dir: str,
    prompts: List[str],
    *,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
) -> List[str]:
    """Sample completions from base + LoRA adapter (post-DPO model)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model_id, trust_remote_code=True)
    try:
        from peft import PeftModel
        if os.path.isdir(adapter_dir) and any(
            f.startswith("adapter") for f in os.listdir(adapter_dir)
        ):
            model = PeftModel.from_pretrained(model, adapter_dir)
            print(f"Loaded LoRA adapter from {adapter_dir}")
    except Exception as e:
        print(f"Adapter not loaded ({e}); using base model")

    model.eval()
    device = next(model.parameters()).device
    out: List[str] = []
    for p in prompts:
        enc = tok(p, return_tensors="pt", truncation=True, max_length=512)
        enc = {k: v.to(device) for k, v in enc.items()}
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0.0,
            pad_token_id=tok.pad_token_id,
        )
        text = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out.append(text.strip())
    return out
