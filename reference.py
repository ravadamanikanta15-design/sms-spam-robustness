"""Measure the feature compression cost on the reviewed split with a sparse SVM."""
import pandas as pd
from sklearn.svm import SVC
from followup import OUTPUT, SEEDS, training_sets, collect_metrics
from run import accepted
import core


def main():
    train, test = core.split(core.load_data())
    base = core.subsample(train)
    harden = accepted(OUTPUT / "rewrites_train.jsonl")
    attack = accepted(OUTPUT / "rewrites_test.jsonl")
    assert set(harden.id) <= set(base[base.y == 1].index)
    assert set(attack.id) <= set(test[test.y == 1].index)
    transformer = core.Featurizer().fit(train.text)

    def features(messages):
        return transformer.tfidf.transform([core.clean(text) for text in messages])

    rows = []
    for seed in SEEDS:
        for variant, (texts, labels) in training_sets(train, base, harden, seed).items():
            model = SVC(kernel="rbf").fit(features(texts), labels)
            rows.append({"Seed": seed, "Training": variant, "Model": "Full TF-IDF SVM",
                         "Features": len(transformer.tfidf.vocabulary_),
                         **collect_metrics(model, features, test, attack)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "feature_control.csv", index=False)
    print(frame.groupby("Training")[["Clean F1", "Attacked recall", "False-positive rate"]].mean())


if __name__ == "__main__":
    main()
