"""Configuration for Week 7 notebooks (Alignment — RLHF, DPO, GRPO)"""

import os
import platform
from pathlib import Path

# Project roots (config.py lives at Homework7-Submission/src/config.py)
_HW7_ROOT  = Path(__file__).resolve().parent.parent       # .../Homework7-Submission
_REPO_ROOT = _HW7_ROOT.parent                              # .../inferenceAI
_HW5_ROOT  = _REPO_ROOT / "Homework5-Submission"
_HW6_ROOT  = _REPO_ROOT / "Homework6-Submission"

# Selected path: "A" = Cloud-only conceptual, "B" = HF+TRL real DPO, "C" = Hybrid
PATH = "B"

# Default LLM models for inference and judge calls
CLAUDE_MODEL        = "claude-sonnet-4-6"
CLAUDE_HAIKU_MODEL  = "claude-haiku-4-5-20251001"
OLLAMA_MODEL        = "qwen3.5:27b"

# Optional OpenAI for cross-model judge experiments
OPENAI_MODEL          = "gpt-4o-mini"
OPENAI_FALLBACK_MODEL = "gpt-3.5-turbo"
OPENAI_AVAILABLE      = bool(os.environ.get("OPENAI_API_KEY"))

# Base model for alignment training — tiny so it runs on a laptop CPU/MPS.
# Continuity with HW5/6 (we keep aligning the same Qwen2.5-0.5B family).
BASE_MODEL_HF  = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_MODEL_MLX = "mlx-community/Qwen2.5-0.5B-Instruct-bf16"

# Optional pre-existing SFT artifacts from HW5 (consumed by NB01 if present)
HW5_ADAPTER_PATH = str(_HW5_ROOT / "outputs" / "sft_adapter")
HW5_DATASET_PATH = str(_HW5_ROOT / "outputs" / "synthetic_dataset.jsonl")
HW6_ABLATION_DIR = str(_HW6_ROOT / "outputs" / "ablation")

# Canonical 2026 preference datasets (HuggingFace Hub)
ULTRAFEEDBACK_HF = "trl-lib/ultrafeedback_binarized"        # canonical DPO dataset
HH_RLHF_HF       = "Anthropic/hh-rlhf"                       # legacy helpful+harmless
ULTRAFEEDBACK_TINY_LIMIT = 64                                # rows we actually load on a laptop

# Auto-detect training backend unless overridden by env var
def _detect_backend() -> str:
    override = os.environ.get("ALIGN_BACKEND", "").lower()
    if override in ("hf", "mlx"):
        return override
    is_apple = (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
    )
    if is_apple:
        try:
            import mlx  # noqa: F401
            return "mlx"
        except ImportError:
            pass
    return "hf"

ALIGN_BACKEND = _detect_backend()

# Output sub-directories (built lazily by helpers)
OUTPUTS_DIR        = str(_HW7_ROOT / "outputs")
PREF_DATA_PATH     = str(_HW7_ROOT / "outputs" / "preference_data.jsonl")
REWARD_MODEL_DIR   = str(_HW7_ROOT / "outputs" / "reward_model")
DPO_ADAPTER_DIR    = str(_HW7_ROOT / "outputs" / "dpo_adapter")
ITERATIVE_DIR      = str(_HW7_ROOT / "outputs" / "iterative_dpo")
EVAL_DIR           = str(_HW7_ROOT / "outputs" / "alignment_eval")
