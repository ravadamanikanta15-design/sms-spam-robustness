"""End-to-end experiment.

  python run.py clean                 # train and score on the clean test set (no LLM)
  python run.py all --backend groq    # clean + attack + hardening + table
  python run.py all --backend local   # same, with local Qwen2.5
Rewriting is cached in results/*.jsonl, so an interrupted run resumes where it stopped.
After a manual check, set "accepted": false on bad rows and run: python run.py evaluate
"""
import argparse
import json
import re

import pandas as pd

import core
import llm as llm_mod

ATTACK_FILE = core.OUT_DIR / "rewrites_test.jsonl"
HARDEN_FILE = core.OUT_DIR / "rewrites_train.jsonl"


def generate(llm, frame, path, attempts=3):
    """Rewrite spam rows, quality-gate them, regenerate failures."""
    done = {(r["id"], r["style"]) for r in core.read_rewrites(path) if r["accepted"]}
    todo = [(int(i), core.mask(t)) for i, t in frame[frame.y == 1].text.items()]
    for attempt in range(attempts):
        pending = [(i, t) for i, t in todo if any((i, s) not in done for s in core.STYLES)]
        if not pending:
            break
        print(f"{path.name}: attempt {attempt + 1}, {len(pending)} messages left")
        for start in range(0, len(pending), llm.batch):
            chunk = pending[start:start + llm.batch]
            try:
                out = llm_mod.rewrite(llm, [t for _, t in chunk])
                rows = []
                for k, (i, original) in enumerate(chunk):
                    for style in core.STYLES:
                        value = out.get(k, {}).get(style, "")
                        text = value.strip() if isinstance(value, str) else ""
                        keeps = all(len(re.findall(rf"\b{tok}\b", original)) ==
                                    len(re.findall(rf"\b{tok}\b", text)) for tok in ("URL", "NUM"))
                        keeps = keeps and core.mask(text) == re.sub(r"\s+", " ", text).strip()
                        if (i, style) not in done and text and keeps and text.lower() != original.lower():
                            rows.append({"id": i, "style": style, "original": original,
                                         "rewrite": text, "model": llm.model,
                                         "judge_model": llm.judge_model})
                if not rows:
                    continue
                ok = llm_mod.judge(llm, [(r["original"], r["rewrite"]) for r in rows])
            except Exception as error:   # keep what is already saved; retry on next attempt
                print("  batch failed:", type(error).__name__, str(error)[:200])
                if type(error).__name__ in ("AuthenticationError", "PermissionDeniedError",
                                            "NotFoundError", "APIConnectionError"):
                    raise
                continue
            with path.open("a", encoding="utf-8") as handle:
                for n, row in enumerate(rows):
                    row["accepted"] = n in ok
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if row["accepted"]:
                        done.add((row["id"], row["style"]))
    wanted = len(todo) * len(core.STYLES)
    print(f"{path.name}: {len(done)}/{wanted} rewrites accepted")


def accepted(path):
    rows = {(r["id"], r["style"]): r for r in core.read_rewrites(path) if r["accepted"]}
    return pd.DataFrame(rows.values())


def evaluate():
    featurizer, models, sub, test = core.baseline()
    attack, harden = accepted(ATTACK_FILE), accepted(HARDEN_FILE)
    hardened = None
    if len(harden):
        harden = harden[harden.id.isin(sub.index)]
        texts = list(sub.text) + list(harden.rewrite)
        hardened = core.fit_models(featurizer, texts, list(sub.y) + [1] * len(harden))

    table, detail = [], []
    ham = test[test.y == 0]
    for name, model in models.items():
        pred = pd.Series(model.predict(featurizer(test.text)), index=test.index)
        clean = core.scores(test.y, pred)
        row = {"Model": name, "Clean precision": clean["precision"], "Clean recall": clean["recall"],
               "Clean F1": clean["f1"]}
        if len(attack):
            # Paired comparison: clean recall on exactly the messages that were rewritten
            before = pred.loc[attack.id].to_numpy()
            x = featurizer(attack.rewrite)
            after = model.predict(x)
            row["Attacked recall"] = after.mean()
            row["Recall drop"] = before.mean() - after.mean()
            row["Attack success rate"] = ((before == 1) & (after == 0)).sum() / max((before == 1).sum(), 1)
            for style in core.STYLES:
                m = (attack["style"] == style).to_numpy()
                if m.any():
                    detail.append({"Model": name, "Style": style, "n": int(m.sum()),
                                   "Clean recall": before[m].mean(), "Attacked recall": after[m].mean()})
            if hardened:
                h = hardened[name]
                h_after = h.predict(x)
                row["After hardening"] = h_after.mean()
                row["Recovery"] = h_after.mean() - after.mean()
                row["Hardened false-positive rate"] = h.predict(featurizer(ham.text)).mean()
        row["False-positive rate"] = pred.loc[ham.index].mean()
        table.append(row)

    table = pd.DataFrame(table)
    table.to_csv(core.OUT_DIR / "table1.csv", index=False)
    if detail:
        pd.DataFrame(detail).to_csv(core.OUT_DIR / "by_style.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(f"\ntrain subsample: {len(sub)} | test: {len(test)} ({int(test.y.sum())} spam) "
          f"| attack rewrites: {len(attack)} | hardening rewrites: {len(harden)}")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["clean", "attack", "harden", "evaluate", "all"])
    parser.add_argument("--backend", choices=["groq", "local"], default="groq")
    parser.add_argument("--limit", type=int, help="only the first N spam messages (quick trial)")
    args = parser.parse_args()
    core.OUT_DIR.mkdir(exist_ok=True)
    if args.step in ("attack", "harden", "all"):
        llm = llm_mod.backend(args.backend)
        train, test = core.split(core.load_data())
        sub = core.subsample(train)
        pick = lambda f: f[f.y == 1].head(args.limit) if args.limit else f
        if args.step in ("attack", "all"):
            generate(llm, pick(test), ATTACK_FILE)
        if args.step in ("harden", "all"):
            generate(llm, pick(sub), HARDEN_FILE)
    evaluate()


if __name__ == "__main__":
    main()
