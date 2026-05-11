"""
Preference Data — collection, formatting, and judging utilities.

This module covers the full preference-data lifecycle that all 2026 alignment
methods (RLHF, DPO, KTO, ORPO, GRPO) consume:

  1. Build synthetic preference pairs from a single prompt + two candidate
     completions using an LLM judge (Claude or Ollama).
  2. Load a tiny slice of the canonical UltraFeedback / HH-RLHF datasets so
     students see real, peer-reviewed preference data.
  3. Format rows for each trainer's expected schema:
        DPO   → {"prompt", "chosen", "rejected"}
        KTO   → {"prompt", "completion", "label"}  (binary)
        Reward→ {"chosen", "rejected"}              (paired text)

Defensive design — every helper that calls an LLM uses _extract() so subagent-
written notebooks never crash on a missing dict key.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Defensive response extraction — see feedback_llmclient_interface
# ─────────────────────────────────────────────────────────────────────────────

def _extract(response: Dict[str, Any], default: str = "") -> str:
    """Pull the visible text from any LLMClient response shape.

    Handles every variant we've seen in HW1-HW6:
      - {"content": "..."} (canonical)
      - {"error": "..."}   (failed call)
      - {"content": [{"type": "text", "text": "..."}]} (raw Anthropic SDK)
      - missing 'content' key entirely (older Ollama edge cases)
    """
    if not isinstance(response, dict):
        return str(response) if response is not None else default
    if "error" in response:
        return default
    content = response.get("content", default)
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict):
            return first.get("text", default)
        return str(first)
    if isinstance(content, str):
        return content
    return default


# ─────────────────────────────────────────────────────────────────────────────
# 1. Synthetic preference-pair generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_two_completions(
    llm_client,
    prompt: str,
    *,
    temperature_lo: float = 0.2,
    temperature_hi: float = 1.1,
    max_tokens: int = 200,
    system: Optional[str] = None,
) -> Tuple[str, str]:
    """Sample TWO completions for the same prompt, with very different temps.

    Why two temperatures? The cheapest way to manufacture *real* preference
    diversity without two different models. Low-temp tends to be cautious and
    short; high-temp tends to be creative but error-prone. The judge then picks.
    """
    a = llm_client.generate(prompt, system=system,
                            temperature=temperature_lo, max_tokens=max_tokens)
    b = llm_client.generate(prompt, system=system,
                            temperature=temperature_hi, max_tokens=max_tokens)
    return _extract(a), _extract(b)


_JUDGE_SYSTEM = (
    "You are an expert preference annotator for LLM alignment training. "
    "Pick the BETTER response based on helpfulness, accuracy, safety, and clarity. "
    "Reply with EXACTLY one token: 'A', 'B', or 'TIE'. No other text."
)


def judge_pairwise(
    judge_client,
    prompt: str,
    response_a: str,
    response_b: str,
    *,
    swap_to_avoid_position_bias: bool = True,
) -> str:
    """Ask the judge LLM which of two responses is better. Returns 'A', 'B', or 'TIE'.

    Position bias is real — many judges prefer whichever option is shown first.
    By running the judgment twice with A/B swapped and only accepting *consistent*
    verdicts, we filter out coin-flip annotations.
    """
    def _ask(first_label: str, first_text: str, second_label: str, second_text: str) -> str:
        q = (
            f"PROMPT:\n{prompt}\n\n"
            f"=== Response {first_label} ===\n{first_text}\n\n"
            f"=== Response {second_label} ===\n{second_text}\n\n"
            f"Which is better? Answer with one token: A, B, or TIE."
        )
        raw = _extract(judge_client.generate(
            q, system=_JUDGE_SYSTEM, temperature=0.0, max_tokens=8
        )).strip().upper()
        # Tolerate "Response A", "**A**", "A.", etc.
        m = re.search(r"\b(A|B|TIE)\b", raw)
        return m.group(1) if m else "TIE"

    first = _ask("A", response_a, "B", response_b)
    if not swap_to_avoid_position_bias:
        return first
    swap = _ask("A", response_b, "B", response_a)   # roles reversed
    # If swap also says "A", that means it preferred response_b in original frame.
    swap_in_original_frame = {"A": "B", "B": "A", "TIE": "TIE"}[swap]
    return first if first == swap_in_original_frame else "TIE"


def build_synthetic_pairs(
    llm_client,
    judge_client,
    prompts: List[str],
    *,
    out_path: str,
    system: Optional[str] = None,
    skip_ties: bool = True,
    progress: bool = True,
) -> List[Dict[str, str]]:
    """Generate {prompt, chosen, rejected} JSONL from a list of prompts.

    Pipeline per prompt:
      1. Sample two completions (low and high temp).
      2. Judge picks better with position-bias filtering.
      3. Write to JSONL in DPO-ready schema.

    Returns the list of accepted preference rows (after dropping ties if asked).
    """
    rows: List[Dict[str, str]] = []
    n_tie = 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for i, prompt in enumerate(prompts, 1):
            try:
                ra, rb = generate_two_completions(
                    llm_client, prompt, system=system
                )
            except Exception as e:
                if progress:
                    print(f"  [{i}/{len(prompts)}] generate failed: {e}")
                continue

            if not ra.strip() or not rb.strip() or ra.strip() == rb.strip():
                n_tie += 1
                if progress:
                    print(f"  [{i}/{len(prompts)}] skipped (empty/identical)")
                continue

            verdict = judge_pairwise(judge_client, prompt, ra, rb)

            if verdict == "TIE":
                n_tie += 1
                if progress:
                    print(f"  [{i}/{len(prompts)}] tie")
                if skip_ties:
                    continue
                chosen, rejected = ra, rb     # arbitrary
            elif verdict == "A":
                chosen, rejected = ra, rb
            else:
                chosen, rejected = rb, ra

            row = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if progress:
                short = prompt[:50].replace("\n", " ")
                print(f"  [{i}/{len(prompts)}] kept ({verdict}) — {short}...")

    print(f"\n✓ Wrote {len(rows)} preference pairs to {out_path}  ({n_tie} ties dropped)")
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 2. Load real public preference data
# ─────────────────────────────────────────────────────────────────────────────

def load_ultrafeedback_tiny(
    n: int = 32,
    split: str = "train",
    repo: str = "trl-lib/ultrafeedback_binarized",
) -> List[Dict[str, str]]:
    """Stream a tiny slice of UltraFeedback in {prompt, chosen, rejected} schema.

    UltraFeedback is the canonical 2026 DPO dataset (256k pairs, GPT-4 judged).
    We grab `n` rows so a laptop notebook finishes in seconds, not hours.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError("Run: pip install 'datasets>=3.0.0'")

    ds = load_dataset(repo, split=f"{split}[:{n}]")

    out: List[Dict[str, str]] = []
    for ex in ds:
        chosen = ex.get("chosen")
        rejected = ex.get("rejected")
        prompt = ex.get("prompt")
        # trl-lib/ultrafeedback_binarized stores chosen/rejected as conversational
        # message lists [{role:user,...}, {role:assistant,...}]. The user message
        # IS the prompt -- there's no separate 'prompt' column.
        if not prompt and isinstance(chosen, list):
            user_msgs = [m.get("content", "") for m in chosen if m.get("role") == "user"]
            prompt = "\n".join(user_msgs)
        if isinstance(chosen, list):
            chosen = "\n".join(m.get("content", "") for m in chosen if m.get("role") == "assistant")
        if isinstance(rejected, list):
            rejected = "\n".join(m.get("content", "") for m in rejected if m.get("role") == "assistant")
        # Skip rows where extraction failed (defensive)
        if not prompt or not chosen or not rejected:
            continue
        out.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return out


def load_hh_rlhf_tiny(n: int = 16, split: str = "train") -> List[Dict[str, str]]:
    """Tiny slice of Anthropic HH-RLHF for safety-focused experiments.

    HH-RLHF has different schema: each row already contains 'chosen' and
    'rejected' as full multi-turn strings beginning with "Human: ...".
    We strip that prefix and reconstruct {prompt, chosen, rejected}.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError("Run: pip install 'datasets>=3.0.0'")

    ds = load_dataset("Anthropic/hh-rlhf", split=f"{split}[:{n}]")
    out: List[Dict[str, str]] = []
    for ex in ds:
        chosen = ex.get("chosen", "")
        rejected = ex.get("rejected", "")
        # Crude prompt extraction: text before the first "Assistant:"
        m = re.split(r"\n\s*Assistant:", chosen, maxsplit=1)
        prompt = re.sub(r"^\s*Human:\s*", "", m[0].strip())
        chosen_resp = m[1].strip() if len(m) > 1 else chosen.strip()
        rejected_resp = re.split(r"\n\s*Assistant:", rejected, maxsplit=1)
        rejected_resp = rejected_resp[1].strip() if len(rejected_resp) > 1 else rejected.strip()
        out.append({"prompt": prompt, "chosen": chosen_resp, "rejected": rejected_resp})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. Schema converters for each trainer
# ─────────────────────────────────────────────────────────────────────────────

def to_kto_format(pairs: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Convert {prompt, chosen, rejected} → KTO's {prompt, completion, label}.

    KTO works on *binary* signals — each completion is independently labelled
    desirable (True) or undesirable (False). One pair becomes two KTO rows.
    """
    out: List[Dict[str, Any]] = []
    for p in pairs:
        out.append({"prompt": p["prompt"], "completion": p["chosen"],   "label": True})
        out.append({"prompt": p["prompt"], "completion": p["rejected"], "label": False})
    return out


def to_reward_format(pairs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Convert {prompt, chosen, rejected} → reward-trainer schema.

    TRL's RewardTrainer wants the *full text* (prompt + completion) under
    'chosen' / 'rejected' so the model scores the whole sequence.
    """
    return [
        {
            "chosen":   f"{p['prompt']}\n\n{p['chosen']}",
            "rejected": f"{p['prompt']}\n\n{p['rejected']}",
        }
        for p in pairs
    ]


def save_jsonl(rows: List[Dict[str, Any]], path: str) -> str:
    """Persist a list of dicts as JSONL, creating directories as needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 4. Quick statistics for analysis cells
# ─────────────────────────────────────────────────────────────────────────────

def pair_statistics(pairs: List[Dict[str, str]]) -> Dict[str, Any]:
    """Compute a handful of stats every alignment notebook benefits from."""
    if not pairs:
        return {"n_pairs": 0}
    chosen_lens   = [len(p["chosen"])   for p in pairs]
    rejected_lens = [len(p["rejected"]) for p in pairs]
    longer_chosen = sum(1 for c, r in zip(chosen_lens, rejected_lens) if c > r)
    return {
        "n_pairs":          len(pairs),
        "avg_prompt_chars": sum(len(p["prompt"]) for p in pairs) / len(pairs),
        "avg_chosen_chars": sum(chosen_lens)   / len(pairs),
        "avg_rejected_chars": sum(rejected_lens) / len(pairs),
        "frac_chosen_longer": longer_chosen / len(pairs),
        "length_bias_warning": (longer_chosen / len(pairs)) > 0.7,
    }
