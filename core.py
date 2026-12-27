"""Data, features, the four classifiers and metrics (deck slides 7-9)."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA_DIR, OUT_DIR = ROOT / "data", ROOT / "results"
SEED = 42
N_QUBITS = 4
TRAIN_PER_CLASS = 100   # balanced quantum-sized subsample, used by ALL four models
VQC_ITERS = 150
STYLES = ["plain", "formal", "casual"]


def load_data() -> pd.DataFrame:
    """Accepts UCI 'SMSSpamCollection', Kaggle 'spam.csv' or a tab-separated 'sms.tsv'."""
    for name in ["SMSSpamCollection", "spam.csv", "sms.tsv"]:
        path = DATA_DIR / name
        if not path.exists():
            continue
        if name == "spam.csv":
            df = pd.read_csv(path, encoding="latin-1").iloc[:, :2]
        else:
            df = pd.read_csv(path, sep="\t", header=None, quoting=3, encoding="utf-8")
        df.columns = ["label", "text"]
        if df.label.iloc[0] not in ("ham", "spam"):
            df = df.iloc[1:]
        df = df[df.label.isin(["ham", "spam"])].reset_index(drop=True)
        df["y"] = (df.label == "spam").astype(int)
        return df
    raise FileNotFoundError(f"Put SMSSpamCollection, spam.csv or sms.tsv in {DATA_DIR}")


def mask(text: str) -> str:
    """Replace links and numbers with placeholders (case preserved)."""
    text = re.sub(r"(https?://\S+|www\.\S+|\S+\.(com|co\.uk|net|org)\S*)", " URL ", str(text), flags=re.I)
    text = re.sub(r"\d+", " NUM ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean(text: str) -> str:
    return mask(text).lower()


def split(df):
    # Keep original row IDs for traceability. Identical texts must never cross the split.
    unique = df.drop_duplicates(subset="text", keep="first")
    return train_test_split(unique, test_size=0.2, stratify=unique.y, random_state=SEED)


def subsample(train):
    return pd.concat(
        [train[train.y == c].sample(TRAIN_PER_CLASS, random_state=SEED) for c in (0, 1)]
    ).sample(frac=1, random_state=SEED)


class Featurizer:
    """TF-IDF -> SVD(4) -> [0, pi]. Fitted on original training text only."""

    def fit(self, texts):
        x = [clean(t) for t in texts]
        self.tfidf = TfidfVectorizer(sublinear_tf=True, min_df=2)
        self.svd = TruncatedSVD(n_components=N_QUBITS, random_state=SEED)
        self.scale = MinMaxScaler((0, np.pi), clip=True)
        self.scale.fit(self.svd.fit_transform(self.tfidf.fit_transform(x)))
        return self

    def __call__(self, texts):
        x = [clean(t) for t in texts]
        return self.scale.transform(self.svd.transform(self.tfidf.transform(x)))


def make_models(seed=SEED, batched=False):
    algorithm_globals.random_seed = seed
    feature_map = zz_feature_map(N_QUBITS, reps=2)
    if batched:
        from quantum import BatchedVQC
        vqc = BatchedVQC(qubits=N_QUBITS, iterations=VQC_ITERS, seed=seed)
    else:
        vqc = VQC(
            feature_map=feature_map,
            ansatz=real_amplitudes(N_QUBITS, reps=2),
            optimizer=COBYLA(maxiter=VQC_ITERS),
            sampler=StatevectorSampler(seed=seed),
        )
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(kernel="rbf"),
        "QSVC": QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=feature_map, auto_clear_cache=not batched, cache_size=1024)),
        "VQC": vqc,
    }


def fit_models(featurizer, texts, y, seed=SEED, batched=False):
    x, y = featurizer(texts), np.asarray(y)
    models = make_models(seed=seed, batched=batched)
    for name, model in models.items():
        print(f"Training {name} on {len(y)} messages", flush=True)
        model.fit(x, y)
    return models


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f)}


def baseline():
    """Returns (featurizer, models, train_subsample, test)."""
    train, test = split(load_data())
    featurizer = Featurizer().fit(train.text)
    sub = subsample(train)
    return featurizer, fit_models(featurizer, sub.text, sub.y), sub, test


def read_rewrites(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
