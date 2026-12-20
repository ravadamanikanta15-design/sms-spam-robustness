"""Repeat the experiment with independent review and balanced adversarial training."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import core
from run import accepted

OUTPUT = core.OUT_DIR / "followup"
SEEDS = [42, 43, 44]
VARIANTS = ["Baseline", "Spam-only hardening", "Balanced hardening"]


def training_sets(train, base, harden, seed):
    """Keep the test split fixed; bootstrap the original balanced sample for extra seeds."""
    if seed == core.SEED:
        sample = base
    else:
        sample = pd.concat([
            base[base.y == label].sample(core.TRAIN_PER_CLASS, replace=True, random_state=seed)
            for label in (0, 1)
        ]).sample(frac=1, random_state=seed)
    augmented = harden[harden.id.isin(sample.index)]
    spam_texts = list(sample.text) + list(augmented.rewrite)
    spam_labels = list(sample.y) + [1] * len(augmented)
    ham = train[(train.y == 0) & ~train.index.isin(sample.index)].sample(
        len(augmented), random_state=seed
    )
    return {
        "Baseline": (list(sample.text), list(sample.y)),
        "Spam-only hardening": (spam_texts, spam_labels),
        "Balanced hardening": (spam_texts + list(ham.text), spam_labels + [0] * len(ham)),
    }


def collect_metrics(model, features, test, attack):
    prediction = np.asarray(model.predict(features(test.text))).reshape(-1)
    clean = core.scores(test.y, prediction)
    indexed = pd.Series(prediction, index=test.index)
    before = indexed.loc[attack.id].to_numpy()
    after = np.asarray(model.predict(features(attack.rewrite))).reshape(-1)
    false_pos = indexed.loc[test[test.y == 0].index].mean()
    return {
        "Clean precision": clean["precision"],
        "Clean recall": clean["recall"],
        "Clean F1": clean["f1"],
        "Paired clean recall": before.mean(),
        "Attacked recall": after.mean(),
        "Recall drop": before.mean() - after.mean(),
        "Attack success rate": ((before == 1) & (after == 0)).sum() / max((before == 1).sum(), 1),
        "False-positive rate": false_pos,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    train, test = core.split(core.load_data())
    base = core.subsample(train)
    attack = accepted(OUTPUT / "rewrites_test.jsonl")
    harden = accepted(OUTPUT / "rewrites_train.jsonl")
    if attack.empty or harden.empty:
        raise SystemExit("Run review.py first.")
    attack = attack[attack.id.isin(test[test.y == 1].index)]
    harden = harden[harden.id.isin(base[base.y == 1].index)]
    features = core.Featurizer().fit(train.text)
    rows = []
    for seed in args.seeds:
        sets = training_sets(train, base, harden, seed)
        for variant, (texts, labels) in sets.items():
            print(f"Seed {seed}: {variant} ({len(labels)} messages)", flush=True)
            x = features(texts)
            y = np.asarray(labels)
            with threadpool_limits(limits=1):
                for name, model in core.make_models(seed=seed, batched=True).items():
                    print(f"  Training {name}", flush=True)
                    model.fit(x, y)
                    metrics = collect_metrics(model, features, test, attack)
                    rows.append({"Seed": seed, "Training": variant, "Model": name,
                                 "Training size": len(labels), "Ham": int((y == 0).sum()),
                                 "Spam": int((y == 1).sum()), **metrics})
                    pd.DataFrame(rows).to_csv(OUTPUT / "repeat_results.csv", index=False)
    results = pd.DataFrame(rows)
    summary = results.groupby(["Training", "Model"], sort=False)[
        ["Clean F1", "Attacked recall", "False-positive rate"]
    ].agg(["mean", "std"])
    summary.columns = [" ".join(col) for col in summary.columns]
    summary.reset_index().to_csv(OUTPUT / "repeat_summary.csv", index=False)
    baseline = results[results.Training == "Baseline"].set_index(["Seed", "Model"])
    comparison = results[results.Training != "Baseline"].copy()
    comparison["Recovery"] = [
        r["Attacked recall"] - baseline.loc[(r["Seed"], r["Model"]), "Attacked recall"]
        for _, r in comparison.iterrows()
    ]
    comparison.to_csv(OUTPUT / "hardening_comparison.csv", index=False)
    (OUTPUT / "experiment.json").write_text(json.dumps({
        "seeds": args.seeds, "test_messages": len(test), "test_paraphrases": len(attack),
        "training_paraphrases": len(harden), "qubits": core.N_QUBITS,
        "vqc_iterations": core.VQC_ITERS, "measurement_shots": 1024,
        "sampling": "seed 42 original sample; additional seeds bootstrap within each class",
        "augmentation": "balanced variant adds one previously unused training ham per accepted training rewrite",
    }, indent=2) + "\n")
    print(summary.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
