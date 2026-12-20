"""Fill Table 1 in the deck from results/table1.csv (measured values only).

  python fill_ppt.py path/to/deck.pptx
"""
import sys

import pandas as pd
from pptx import Presentation

import core

table = pd.read_csv(core.OUT_DIR / "table1.csv").set_index("Model")
deck = Presentation(sys.argv[1])
attack = [r for r in core.read_rewrites(core.OUT_DIR / "rewrites_test.jsonl") if r["accepted"]]
harden = [r for r in core.read_rewrites(core.OUT_DIR / "rewrites_train.jsonl") if r["accepted"]]
generation_models = sorted({r["model"] for r in attack + harden})
judge_models = sorted({r.get("judge_model", r["model"]) for r in attack + harden})
model_name = ", ".join(generation_models)

def replace_text(shape, old, new):
    """Update a paragraph while retaining the original text-box formatting."""
    if not shape.has_text_frame:
        return
    for paragraph in shape.text_frame.paragraphs:
        if old in paragraph.text:
            updated = paragraph.text.replace(old, new)
            if paragraph.runs:
                paragraph.runs[0].text = updated
                for run in paragraph.runs[1:]:
                    run.text = ""
            else:
                paragraph.text = updated

for slide in deck.slides:
    for shape in slide.shapes:
        replace_text(shape, "Stratified split keeps the same spam share in training and test data",
                     "403 duplicate texts removed; stratified split: 4,136 train, 1,035 test (131 spam)")
        replace_text(shape, "5,574 messages", "5,171 unique texts")
        if model_name:
            replace_text(shape, "a local language model", "a language model via Groq" if model_name.startswith("openai/") else model_name)
            replace_text(shape, "Qwen2.5 rewrites", "LLM rewrites")
            replace_text(shape, "A local model (Qwen2.5-1.5B-Instruct)", f"{model_name}")
            replace_text(shape, "Rewrites come from a single small language model", "Generation and semantic judging use language models")
            replace_text(shape, "Check a sample by hand and discard failures", "Exact placeholder checks and LLM semantic validation")
            if generation_models == judge_models:
                replace_text(shape, "Generation and semantic judging use language models", "The same model generates and judges rewrites")
        if "Attacked recall" in table.columns:
            replace_text(shape, "Table 1  Results to be filled in after the experiments are run.",
                         f"Table 1  Measured results on {len(attack)} accepted test and {len(harden)} training paraphrases.")
            replace_text(shape, f"Table 1  Measured results on {len(attack)} accepted test and {len(harden)} training paraphrases.",
                         f"Table 1  {len(attack)} test / {len(harden)} training paraphrases. Recall drop uses paired test messages.")
        if not shape.has_table or shape.table.cell(0, 0).text.strip() != "Model":
            continue
        grid = shape.table
        heads = [c.text.strip() for c in grid.rows[0].cells]
        for r in range(1, len(grid.rows)):
            model = grid.cell(r, 0).text.strip()
            for c, head in enumerate(heads[1:], 1):
                if head in table.columns and model in table.index and pd.notna(table.loc[model, head]):
                    runs = grid.cell(r, c).text_frame.paragraphs[0].runs
                    value = f"{table.loc[model, head]:.2f}"
                    if runs:
                        runs[0].text = value      # keeps the deck's font and size
                    else:
                        grid.cell(r, c).text = value
deck.save(core.OUT_DIR / "deck_filled.pptx")
print("saved", core.OUT_DIR / "deck_filled.pptx")
