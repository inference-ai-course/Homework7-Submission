"""
Reward Model training — Bradley-Terry pairwise reward learning.

The classical RLHF stack (PPO-style) needs an explicit reward model that
scores any (prompt, response) pair. Modern DPO collapses this into the policy,
but understanding RM training is still essential because:

  - GRPO uses an internal RM signal (group baseline).
  - Iterative DPO regenerates preferences with a learned RM proxy.
  - Reward-hacking analysis requires inspecting RM scores.

This module wraps `trl.RewardTrainer` for laptop-scale demos.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class RewardModelArtifact:
    """A handle to the trained reward model + its tokenizer."""
    model: Any
    tokenizer: Any
    output_dir: str


def _tokenizer_kwarg(trainer_cls) -> str:
    """TRL renamed `tokenizer=` → `processing_class=` in v0.13. Detect at runtime."""
    import inspect
    params = inspect.signature(trainer_cls.__init__).parameters
    return "processing_class" if "processing_class" in params else "tokenizer"


def train_reward_model(
    base_model_id: str,
    pairs: List[Dict[str, str]],
    output_dir: str,
    *,
    max_steps: int = 30,
    batch_size: int = 2,
    learning_rate: float = 1e-5,
    max_length: int = 256,
) -> RewardModelArtifact:
    """Train a tiny Bradley-Terry reward model on pairwise preference data.

    `pairs` should be in TRL reward-trainer format: list of
    {"chosen": <full text>, "rejected": <full text>}.

    Returns the trained model + tokenizer for inline scoring.
    """
    try:
        from datasets import Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from trl import RewardConfig, RewardTrainer
    except ImportError as e:
        raise RuntimeError(
            f"Reward training needs HF stack: {e}\n"
            "Install: pip install 'transformers>=4.46' 'trl>=0.16' 'datasets>=3.0' 'accelerate>=1.0'"
        )

    print(f"📥 Loading {base_model_id} as a 1-class regression head…")
    tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_id, num_labels=1, trust_remote_code=True
    )
    model.config.pad_token_id = tok.pad_token_id

    ds = Dataset.from_list(pairs)
    print(f"📚 Training set: {len(ds)} preference pairs")

    cfg_kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=1,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        logging_steps=max(1, max_steps // 5),
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        max_length=max_length,
        bf16=False,
        fp16=False,
    )
    # Force CPU on Apple Silicon -- MPS + TRL + PEFT has known device-mismatch bugs
    import inspect as _inspect
    _cfg_sig = _inspect.signature(RewardConfig.__init__).parameters
    if "use_cpu" in _cfg_sig:
        cfg_kwargs["use_cpu"] = True
    elif "no_cuda" in _cfg_sig:
        cfg_kwargs["no_cuda"] = True
    cfg = RewardConfig(**cfg_kwargs)

    tok_key = _tokenizer_kwarg(RewardTrainer)
    trainer_kwargs = {
        "model": model,
        "args": cfg,
        "train_dataset": ds,
        tok_key: tok,
    }
    print(f"⚙️  Using `{tok_key}=` (TRL API style) — training {max_steps} steps…")
    trainer = RewardTrainer(**trainer_kwargs)
    trainer.train()

    os.makedirs(output_dir, exist_ok=True)
    return RewardModelArtifact(model=model, tokenizer=tok, output_dir=output_dir)


def score_response(
    artifact: RewardModelArtifact,
    prompt: str,
    response: str,
) -> float:
    """Score a single (prompt, response) pair with the trained reward model."""
    import torch
    text = f"{prompt}\n\n{response}"
    enc = artifact.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    # Move inputs to wherever the model lives (CPU/MPS/CUDA)
    device = next(artifact.model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = artifact.model(**enc)
    return float(out.logits.squeeze().item())


def reward_accuracy(
    artifact: RewardModelArtifact,
    eval_pairs: List[Dict[str, str]],
) -> Tuple[float, List[Tuple[float, float, bool]]]:
    """Compute the % of held-out pairs where RM(chosen) > RM(rejected).

    Returns (accuracy, [(score_chosen, score_rejected, correct), ...]).
    A random model scores 0.5; a strong RM hits 0.7-0.85 on UltraFeedback.
    """
    scored: List[Tuple[float, float, bool]] = []
    correct = 0
    for p in eval_pairs:
        # Pairs in reward-trainer schema have 'chosen'/'rejected' as full text
        sc = score_response(artifact, "", p.get("chosen", ""))
        sr = score_response(artifact, "", p.get("rejected", ""))
        ok = sc > sr
        scored.append((sc, sr, ok))
        correct += int(ok)
    acc = correct / len(eval_pairs) if eval_pairs else 0.0
    return acc, scored
