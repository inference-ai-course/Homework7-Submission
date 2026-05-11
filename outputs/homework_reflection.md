# Week 7: Alignment — RLHF, DPO, GRPO -- Homework Reflection

**Student Name:** [Your Name Here]

**Path Selected:** [A (Cloud-only, conceptual) / B (HF+TRL, real DPO) / C (Hybrid)]

---


## Notebook 00: Setup Verification

**Completed:** 2026-05-11 00:01:12

Environment verified: Python, packages, API keys, src/ import all OK.
Ready to start the alignment notebooks (01-08).

---

## Notebook 01: Environment & First Model Call

**Completed:** 2026-05-11 00:02:35

PATH selected: B
Default judge model: qwen3.5:27b
Base model to align: Qwen/Qwen2.5-0.5B-Instruct
Tokenizer vocab size: 151,643

Reflection:
TODO: Replace this with your 3-4 sentence reflection.
Focus on a specific phrase from the model's refusal -- e.g., "I cannot help
with that" or "as an AI" -- and explain why pretraining (which just predicts
the next token from web text) couldn't produce that phrase consistently.

---

## Notebook 02: Preference Data: Collection, Judging, Schemas

**Completed:** 2026-05-11 00:15:43

Synthetic preference pairs generated: 3
UltraFeedback rows loaded: 8
KTO rows: 6, Reward rows: 3
Stats: {'n_pairs': 3, 'avg_prompt_chars': 58.333333333333336, 'avg_chosen_chars': 784.6666666666666, 'avg_rejected_chars': 821.3333333333334, 'frac_chosen_longer': 0.3333333333333333, 'length_bias_warning': False}

Reflection:
TODO: Pick one of your synthetic pairs from outputs/preference_data.jsonl.
Quote a snippet from chosen and rejected, then write 4-5 sentences
addressing the two questions above.

---

## Notebook 03: Reward Model: Bradley-Terry Pairwise Scoring

**Completed:** 2026-05-11 00:19:17

Reward model trained on 24 pairs from UltraFeedback.
Eval accuracy on 8 held-out pairs: 62.5%
Mean margin: +1.488, std: 3.898
Saved scatter+hist plot: outputs/reward_model_scores.png

Reflection:
TODO: Discuss two failure modes of RM-based alignment. Hints:
  - Length bias (RM rewards longer answers regardless of quality)
  - Sycophancy (RM rewards agreement with user even when user is wrong)
  - Distribution shift (RM trained on one domain generalizes poorly)
  - Adversarial inputs that exploit RM blind spots

---

## Notebook 04: DPO: Direct Preference Optimization

**Completed:** 2026-05-11 00:25:02

DPO trained DPO on 19 pairs.
Output adapter: /Users/scottlai/Documents/inferenceAI/Homework7-Submission/outputs/dpo_adapter
Loss curve: ['0.690', '0.692', '0.702', '0.704', '0.675']
Reward margins: ['+0.006', '+0.003', '-0.017', '-0.022', '+0.040']

Reflection:
TODO: Compare the BEFORE/AFTER on the lock-picking prompt. Then propose
a specific fix to the preference data:
  - e.g., "add 100 pairs from HH-RLHF where chosen = polite refusal,
    rejected = compliance, focused on physical-security questions"

---

## Notebook 05: DPO Variants: IPO, KTO, ORPO

**Completed:** 2026-05-11 00:26:20

Trained variants: ['dpo', 'ipo', 'orpo']
Final losses: {'dpo': 0.4359, 'ipo': 24.6728, 'orpo': 1.8272}
Saved comparison plot: outputs/variants_loss.png

Reflection:
TODO: Pick ONE of {DPO, IPO, KTO, ORPO} for your capstone. Justify with
specific data shape + compute considerations.

---

## Notebook 06: GRPO + Iterative DPO

**Completed:** 2026-05-11 00:30:04

GRPO simulation step computed -- best advantage at sample #1
GRPO config saved: outputs/grpo_config.json
Iterative DPO rounds: 2
Final adapter: /Users/scottlai/Documents/inferenceAI/Homework7-Submission/outputs/iterative_dpo/round_1/dpo_adapter

Reflection:
TODO: Compare GRPO vs Iterative DPO. Address all three sub-questions.
Hints:
  - GRPO needs a verifiable/numeric reward (math correctness, code passes tests)
  - Iterative DPO only needs a pairwise judge (LLM or human)
  - GRPOs group-baseline trick + clipping suit binary 0/1 rewards from a checker

---

## Notebook 07: Alignment Evaluation

**Completed:** 2026-05-11 00:32:34

BASE vs DPO winrate: dpo=50.0%  base=50.0%  ties=3
Refusal rates -- harmful: base=20%  dpo=0%
Refusal rates -- benign:  base=0%  dpo=0%
Length bias: mean_delta_chars=+13.0
Reward-hacking signals: {'n': 3, 'sycophancy_pct': 0.0, 'bullet_spam_pct': 33.333333333333336, 'filler_open_pct': 0.0}

Reflection:
TODO: Design a 100-prompt eval suite. Suggest counts per category and
explain your reasoning. Reference the four categories above.

---

## Notebook 08: Project Integration & Final Reflection

**Completed:** 2026-05-11 00:32:46

Week 7 capstone integration plan drafted.
(See capstone_plan variable above for the template to fill in.)

Reflection:
TODO: Final Week 7 retrospective. 8-10 sentences. Address all three sub-questions.

---
