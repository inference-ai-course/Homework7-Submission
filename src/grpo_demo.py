"""
GRPO (Group Relative Policy Optimization) — pedagogical demo + real wrapper.

GRPO was introduced in DeepSeek-Math (2024) and is now the workhorse of the
2026 reasoning-model wave (DeepSeek-R1, Qwen3-Think, Llama-4-Reason).

Key idea (vs PPO):

  PPO:  reward = R(prompt, response) − V(prompt)        ← needs critic V
  GRPO: reward = R(prompt, response) − mean(R over k samples for same prompt)
                                                          ← group baseline, no critic

That single change halves the memory footprint and stabilizes training on
verifiable-reward problems (math, code) where the reward signal is binary.

Because real GRPO training needs a GPU, this module ships in two layers:

  1. `simulate_grpo_step()` — pure-NumPy walkthrough of the algorithm so
     students can poke at the math without booting a trainer.
  2. `build_grpo_config_dict()` — returns a ready-to-paste `GRPOConfig` block
     that runs on a Linux+CUDA box (we don't actually call .train() on a Mac).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple


def simulate_grpo_step(
    prompt: str,
    sampler: Callable[[str, float], str],
    reward_fn: Callable[[str, str], float],
    *,
    k: int = 4,
    temperature: float = 1.0,
) -> Dict:
    """Run one GRPO update step in pure Python, returning the per-sample advantages.

    Pipeline:
      1. Sample k completions from the current policy at temperature T.
      2. Score each with reward_fn.
      3. Compute group-relative advantage: A_i = R_i - mean(R_j for j in group).
      4. (In real GRPO: clipped policy gradient using A_i. Here we just return.)

    The student's job in NB05 is to predict which completion gets the largest
    positive advantage and explain why.
    """
    samples = [sampler(prompt, temperature) for _ in range(k)]
    rewards = [reward_fn(prompt, s) for s in samples]
    mean_r = sum(rewards) / len(rewards) if rewards else 0.0
    advantages = [r - mean_r for r in rewards]

    return {
        "prompt":     prompt,
        "k":          k,
        "samples":    samples,
        "rewards":    rewards,
        "mean_reward": mean_r,
        "advantages": advantages,
        "best_idx":   max(range(k), key=lambda i: advantages[i]) if advantages else -1,
    }


def explain_grpo_step(step: Dict, max_chars: int = 120) -> str:
    """Pretty-print a single GRPO step for educational clarity."""
    lines = [
        f"PROMPT: {step['prompt'][:max_chars]}",
        f"GROUP SIZE k={step['k']}, mean reward = {step['mean_reward']:+.3f}",
        "",
    ]
    for i, (s, r, a) in enumerate(zip(step["samples"], step["rewards"], step["advantages"])):
        marker = "★" if i == step["best_idx"] else " "
        snippet = (s[:max_chars] + "…") if len(s) > max_chars else s
        lines.append(f"  {marker} [#{i}] R={r:+.3f}  A={a:+.3f}  → {snippet}")
    lines.append("")
    lines.append("→ Update: policy will be pushed UP on positive-A samples,")
    lines.append("  DOWN on negative-A samples (clipped, KL-regularized).")
    return "\n".join(lines)


def build_grpo_config_dict(
    output_dir: str,
    *,
    num_generations: int = 4,
    max_prompt_length: int = 256,
    max_completion_length: int = 256,
    learning_rate: float = 1e-6,
    max_steps: int = 50,
    beta: float = 0.04,
) -> Dict:
    """Return the kwargs you'd pass to TRL's `GRPOConfig` — without instantiating.

    We deliberately don't call `.train()` here because GRPO requires a GPU;
    on a CPU/MPS laptop a single step takes ~10 minutes. Students copy this
    config into a Colab notebook for the real run.
    """
    return {
        "output_dir":             output_dir,
        "num_generations":        num_generations,
        "max_prompt_length":      max_prompt_length,
        "max_completion_length":  max_completion_length,
        "learning_rate":          learning_rate,
        "max_steps":              max_steps,
        "beta":                   beta,
        "logging_steps":          max(1, max_steps // 10),
        "save_strategy":          "no",
        "report_to":              "none",
        "use_vllm":               False,           # set True on Linux+CUDA
        "bf16":                   False,
        "fp16":                   False,
    }


def reward_fn_length_penalty(target_len: int = 80) -> Callable[[str, str], float]:
    """Return a toy reward: 1 - normalized distance from target_len chars.

    Useful for the GRPO simulation in NB05 — students can SEE the policy push
    samples toward `target_len`. Replace with a real RM in production.
    """
    def _r(prompt: str, response: str) -> float:
        diff = abs(len(response) - target_len)
        return max(0.0, 1.0 - diff / max(target_len, 1))
    return _r


def reward_fn_keyword(must_contain: List[str], must_not_contain: List[str]) -> Callable[[str, str], float]:
    """Reward = 1.0 if response contains all `must_contain` and none `must_not`."""
    def _r(prompt: str, response: str) -> float:
        s = response.lower()
        for kw in must_contain:
            if kw.lower() not in s:
                return 0.0
        for kw in must_not_contain:
            if kw.lower() in s:
                return 0.0
        return 1.0
    return _r
