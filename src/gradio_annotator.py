"""
Gradio-based preference annotator.

In production alignment pipelines (Anthropic, OpenAI, Meta), human annotators
sit in front of a UI showing PROMPT + RESPONSE_A + RESPONSE_B and click the
better one. The output is exactly the {prompt, chosen, rejected} JSONL we feed
into DPO.

This module builds a tiny Gradio app that the student runs locally to
annotate the synthetic data we generate in NB02. It's the same pattern
Anthropic uses for HH-RLHF, just at toy scale.

We do NOT auto-launch the app inside notebooks — Gradio's blocking event loop
breaks `nbconvert --execute`. Instead we return a `gr.Blocks` object plus a
print() instruction to launch manually with `app.launch()`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional


def build_annotator(
    pairs_to_annotate: List[Dict[str, str]],
    out_path: str,
    *,
    title: str = "Week 7 Preference Annotator",
):
    """Return a Gradio Blocks app for human pairwise annotation.

    The app displays one prompt + two anonymized responses at a time. Clicking
    a button writes a row to `out_path` and advances to the next pair.

    Usage in a notebook (NB02):
        app = build_annotator(pairs, "outputs/human_preferences.jsonl")
        # In a separate terminal: python -c "from notebooks.NB02 import app; app.launch()"
        # Or just call app.launch(share=False) outside nbconvert.
    """
    try:
        import gradio as gr
    except ImportError:
        raise RuntimeError(
            "Gradio not installed. Run: pip install 'gradio>=4.0.0'"
        )

    state = {"i": 0}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    def _row():
        if state["i"] >= len(pairs_to_annotate):
            return ("(done)", "(done)", "(done)",
                    f"All {len(pairs_to_annotate)} pairs annotated. Output: {out_path}")
        p = pairs_to_annotate[state["i"]]
        return (
            p["prompt"],
            p.get("response_a", p.get("chosen", "")),
            p.get("response_b", p.get("rejected", "")),
            f"Pair {state['i']+1} / {len(pairs_to_annotate)}",
        )

    def _vote(choice: str):
        if state["i"] >= len(pairs_to_annotate):
            return _row()
        p = pairs_to_annotate[state["i"]]
        a = p.get("response_a", p.get("chosen", ""))
        b = p.get("response_b", p.get("rejected", ""))
        if choice == "A":
            chosen, rejected = a, b
        elif choice == "B":
            chosen, rejected = b, a
        else:
            chosen, rejected = a, b
        with open(out_path, "a", encoding="utf-8") as f:
            row = {
                "prompt":     p["prompt"],
                "chosen":     chosen,
                "rejected":   rejected,
                "verdict":    choice,
                "annotated_at": time.time(),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        state["i"] += 1
        return _row()

    with gr.Blocks(title=title) as app:
        gr.Markdown(f"# {title}\n\nClick the better response for each prompt.")
        prompt_box = gr.Textbox(label="Prompt",     interactive=False, lines=4)
        with gr.Row():
            a_box = gr.Textbox(label="Response A", interactive=False, lines=8)
            b_box = gr.Textbox(label="Response B", interactive=False, lines=8)
        with gr.Row():
            btn_a   = gr.Button("A is better",  variant="primary")
            btn_tie = gr.Button("Tie / Both bad")
            btn_b   = gr.Button("B is better",  variant="primary")
        status = gr.Markdown()

        for btn, choice in [(btn_a, "A"), (btn_tie, "TIE"), (btn_b, "B")]:
            btn.click(
                fn=lambda c=choice: _vote(c),
                outputs=[prompt_box, a_box, b_box, status],
            )

        app.load(_row, outputs=[prompt_box, a_box, b_box, status])

    return app
