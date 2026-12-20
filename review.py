"""Independent review and targeted regeneration of the SMS paraphrases."""
import argparse
import json
import re

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import snapshot_download
from scipy.special import softmax
from tokenizers import Tokenizer

import core
import llm

MODEL = "cross-encoder/nli-deberta-v3-small"
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
THRESHOLD = 0.5
OUTPUT = core.OUT_DIR / "followup"
CACHE = core.ROOT / ".model_cache" / "nli-deberta-v3-small"


class IndependentJudge:
    """Require entailment in both directions using a local NLI classifier."""

    def __init__(self):
        if not (CACHE / MODEL_FILE).exists():
            snapshot_download(MODEL, allow_patterns=["config.json", "tokenizer.json", MODEL_FILE],
                              local_dir=CACHE)
        self.tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(CACHE / MODEL_FILE), options,
                                            providers=["CPUExecutionProvider"])
        config = json.loads((CACHE / "config.json").read_text())
        self.entailment = config["label2id"]["entailment"]

    def score(self, pairs):
        scores = []
        for start in range(0, len(pairs), 8):
            batch = pairs[start:start + 8]
            tokens = self.tokenizer.encode_batch(batch)
            inputs = {
                "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
            }
            logits = self.session.run(None, inputs)[0]
            scores.extend(softmax(logits, axis=1)[:, self.entailment].tolist())
        return scores

    def review(self, rows):
        pairs = [(r["original"], r["rewrite"]) for r in rows]
        forward = self.score(pairs)
        reverse = self.score([(b, a) for a, b in pairs])
        return [
            dict(row, nli_model=MODEL, entailment_forward=f, entailment_reverse=b,
                 accepted=bool(min(f, b) >= THRESHOLD and valid(row["original"], row["rewrite"])
                               and row.get("manual_review") != "rejected"))
            for row, f, b in zip(rows, forward, reverse)
        ]


def valid(original, rewrite):
    if not isinstance(rewrite, str) or not rewrite.strip():
        return False
    if original.casefold() == rewrite.strip().casefold():
        return False
    for token in ("URL", "NUM"):
        if len(re.findall(rf"\b{token}\b", original)) != len(re.findall(rf"\b{token}\b", rewrite)):
            return False
    return core.mask(rewrite) == re.sub(r"\s+", " ", rewrite).strip()


def append_rows(path, rows):
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def accepted_rows(path):
    return {(r["id"], r["style"]): r for r in core.read_rewrites(path) if r["accepted"]}


def initial_review(judge, source, destination):
    existing = core.read_rewrites(destination)
    seen = {(r["id"], r["style"], r["rewrite"]) for r in existing}
    rows = []
    for r in core.read_rewrites(source):
        if (r["accepted"] or r.get("manual_review") == "rejected") and (r["id"], r["style"], r["rewrite"]) not in seen:
            rows.append(dict(r, source="original_experiment", original_accepted=r["accepted"]))
    for start in range(0, len(rows), 24):
        reviewed = judge.review(rows[start:start + 24])
        append_rows(destination, reviewed)
        print(f"{destination.name}: independent review {min(start + 24, len(rows))}/{len(rows)}", flush=True)


def regenerate(judge, generator, frame, destination, attempts):
    wanted = {
        (int(i), style): core.mask(text)
        for i, text in frame[frame.y == 1].text.items()
        for style in core.STYLES
    }
    for attempt in range(attempts):
        done = accepted_rows(destination)
        rejected = {(r["id"], r["style"], r["rewrite"].casefold())
                    for r in core.read_rewrites(destination) if not r["accepted"]}
        pending = [(key, text) for key, text in wanted.items() if key not in done]
        if not pending:
            break
        print(f"{destination.name}: retry {attempt + 1}, {len(pending)} missing styles", flush=True)
        for start in range(0, len(pending), 10):
            batch = pending[start:start + 10]
            listing = {i: {"style": key[1], "original": text} for i, (key, text) in enumerate(batch)}
            prompt = (
                "For each item, return one rewrite in the requested style. Preserve every original claim, "
                "condition, timing, fee, and requested action. Keep the exact placeholder counts and never "
                "invent personal information or real links. Preserve currency or rate units, and avoid changing "
                "the order of placeholders. A NUM placeholder can be part of SMS shorthand, so do not guess its "
                "meaning or introduce a new number claim. Change the wording while retaining the meaning. "
                'Return an object mapping each numeric id to a single string.\n' + json.dumps(listing, ensure_ascii=False)
            )
            try:
                generated = llm._json(generator.chat(prompt))
            except (ValueError, KeyError) as error:
                print(f"Invalid response: {type(error).__name__}", flush=True)
                continue
            rows = []
            for i, (key, original) in enumerate(batch):
                text = generated.get(str(i))
                if not valid(original, text) or (key[0], key[1], text.strip().casefold()) in rejected:
                    continue
                rows.append({"id": key[0], "style": key[1], "original": original,
                             "rewrite": text.strip(), "model": generator.model, "source": "targeted_retry"})
            if rows:
                append_rows(destination, judge.review(rows))
            print(f"{destination.name}: {len(accepted_rows(destination))}/{len(wanted)} accepted", flush=True)
    print(f"{destination.name}: final {len(accepted_rows(destination))}/{len(wanted)} accepted", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, default=2, help="targeted retries per missing style")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    judge = IndependentJudge()
    train, test = core.split(core.load_data())
    sets = [("test", test), ("train", core.subsample(train))]
    for name, frame in sets:
        source = core.OUT_DIR / f"rewrites_{name}.jsonl"
        destination = OUTPUT / f"rewrites_{name}.jsonl"
        initial_review(judge, source, destination)
        print(f"{name}: accepted after independent review: {len(accepted_rows(destination))}", flush=True)
    if args.attempts:
        generator = llm.Groq_()
        for name, frame in sets:
            regenerate(judge, generator, frame, OUTPUT / f"rewrites_{name}.jsonl", args.attempts)
    summary = []
    for name, frame in sets:
        rows = core.read_rewrites(OUTPUT / f"rewrites_{name}.jsonl")
        chosen = accepted_rows(OUTPUT / f"rewrites_{name}.jsonl")
        summary.append({"split": name, "requested": int(frame.y.sum()) * len(core.STYLES),
                        "reviewed_candidates": len(rows), "accepted": len(chosen),
                        "covered_messages": len({i for i, _ in chosen})})
    pd.DataFrame(summary).to_csv(OUTPUT / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
