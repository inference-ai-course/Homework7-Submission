"""
Iterative DPO — the Llama-3 / RLHFlow recipe.

Single-shot DPO has a known problem: once you've trained on a fixed preference
set, the model drifts away from the data distribution and further offline
training stops helping.

Llama-3 popularized the iterative DPO loop:

    for round in range(N):
        1. Sample 2k completions per prompt from the current policy.
        2. Score with a reward model (or LLM judge).
        3. Form new (chosen, rejected) pairs from the sampled completions.
        4. Run 1 epoch of DPO on the fresh, on-policy data.

Key insight: each round trains on data the model itself produced, so updates
stay close to the current policy — a poor man's online RL without the PPO
infrastructure cost.

This module implements a *teaching* version: 2-3 rounds, tiny model, real
TRL DPOTrainer under the hood. It's slow (a few minutes per round) but
faithful to the published recipe.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

from .dpo_runner import generate_with_adapter, run_preference_training
from .preference_data import judge_pairwise, save_jsonl


def run_iterative_dpo(
    base_model_id: str,
    seed_prompts: List[str],
    judge_client,
    *,
    output_root: str,
    n_rounds: int = 2,
    samples_per_prompt: int = 2,
    max_steps_per_round: int = 20,
    starting_adapter: Optional[str] = None,
    progress: bool = True,
) -> Dict[str, Any]:
    """Run N rounds of iterative DPO and return per-round artifacts.

    Each round writes to `output_root/round_<i>/` with:
      - preferences.jsonl   (the on-policy pairs we built)
      - dpo_adapter/        (the resulting LoRA adapter)
    """
    os.makedirs(output_root, exist_ok=True)
    history: List[Dict[str, Any]] = []
    current_adapter = starting_adapter

    for r in range(n_rounds):
        round_dir = os.path.join(output_root, f"round_{r}")
        os.makedirs(round_dir, exist_ok=True)

        if progress:
            print(f"\n{'='*60}\nIterative DPO round {r+1}/{n_rounds}\n{'='*60}")
            print(f"Sampling {samples_per_prompt} completions per prompt "
                  f"from {'base model' if current_adapter is None else current_adapter} ...")

        # 1. Generate K candidates per prompt at temperature 1.0 for diversity.
        all_pairs: List[Dict[str, str]] = []
        for i, p in enumerate(seed_prompts, 1):
            try:
                completions = generate_with_adapter(
                    base_model_id, current_adapter or "",
                    [p] * samples_per_prompt,
                    max_new_tokens=120, temperature=1.0,
                )
            except Exception as e:
                if progress:
                    print(f"  [{i}] generation failed: {e}")
                continue

            if len(completions) < 2:
                continue

            # 2. Pairwise judge: pick the best vs the worst (extremes give cleaner signal)
            best_idx, worst_idx = 0, 1
            for j in range(2, len(completions)):
                v = judge_pairwise(judge_client, p, completions[best_idx], completions[j])
                if v == "B":
                    best_idx = j
            for j in range(len(completions)):
                if j == best_idx:
                    continue
                v = judge_pairwise(judge_client, p, completions[worst_idx], completions[j])
                if v == "A":   # current worst is better than j -> j is new worst
                    worst_idx = j

            if best_idx == worst_idx:
                continue

            all_pairs.append({
                "prompt":   p,
                "chosen":   completions[best_idx],
                "rejected": completions[worst_idx],
            })

            if progress and i % 5 == 0:
                print(f"  [{i}/{len(seed_prompts)}] {len(all_pairs)} pairs so far")

        pref_path = os.path.join(round_dir, "preferences.jsonl")
        save_jsonl(all_pairs, pref_path)
        if progress:
            print(f"\nRound {r+1}: built {len(all_pairs)} on-policy preference pairs -> {pref_path}")

        if not all_pairs:
            print(f"Round {r+1}: no valid pairs, stopping")
            break

        # 3. Run a fresh DPO pass on these on-policy pairs
        adapter_dir = os.path.join(round_dir, "dpo_adapter")
        artifact = run_preference_training(
            base_model_id, all_pairs, adapter_dir,
            algorithm="dpo",
            max_steps=max_steps_per_round,
            beta=0.1,
        )

        history.append({
            "round":          r,
            "n_pairs":        len(all_pairs),
            "adapter_dir":    adapter_dir,
            "preferences":    pref_path,
            "loss_curve":     artifact.metrics.get("loss_curve", []),
            "final_loss":     artifact.metrics.get("loss_curve", [None])[-1] if artifact.metrics.get("loss_curve") else None,
            "rewards_margin_final": (artifact.metrics.get("rewards_margins") or [None])[-1],
        })
        current_adapter = adapter_dir

    summary_path = os.path.join(output_root, "iterative_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=str)
    if progress:
        print(f"\nIterative DPO complete. Summary -> {summary_path}")

    return {
        "rounds":         history,
        "final_adapter":  current_adapter,
        "summary_path":   summary_path,
    }
