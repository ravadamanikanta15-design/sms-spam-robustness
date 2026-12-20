"""Demo dashboard:  streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

import core
import llm as llm_mod
from run import ATTACK_FILE, HARDEN_FILE, accepted

st.set_page_config(page_title="SMS spam robustness", layout="wide")
st.title("Quantum vs classical spam filters under LLM rewording")


@st.cache_resource(show_spinner="Training the four classifiers, including simulated quantum circuits...")
def load(n_rewrites):
    featurizer, models, sub, _ = core.baseline()
    hardened = None
    harden = accepted(HARDEN_FILE)
    if n_rewrites:
        harden = harden[harden.id.isin(sub.index)]
        hardened = core.fit_models(featurizer, list(sub.text) + list(harden.rewrite),
                                   list(sub.y) + [1] * len(harden))
    return featurizer, models, hardened


featurizer, models, hardened = load(len(accepted(HARDEN_FILE)))
check, results = st.tabs(["Check a message", "Results"])

with check:
    original = st.text_area("Message", "Your account is blocked. Verify now.")
    if st.button("Rewrite with Groq"):
        try:
            out = llm_mod.rewrite(llm_mod.backend("groq"), [core.mask(original)])
            st.session_state["rewrite"] = out[0]["plain"]
        except (Exception, SystemExit) as error:
            st.error(f"Rewrite failed: {error}")
    rewritten = st.text_area("Reworded version (type it or generate it)", key="rewrite")
    if st.button("Check both", type="primary"):
        texts = [original] + ([rewritten] if rewritten.strip() else [])
        x = featurizer(texts)
        rows = []
        for name, model in models.items():
            row = {"Model": name, "Family": "Quantum" if name in ("QSVC", "VQC") else "Classical"}
            for label, pred in zip(["Original", "Reworded"], np.atleast_1d(model.predict(x))):
                row[label] = "SPAM" if pred else "ham"
            if hardened and len(texts) > 1:
                row["Reworded (hardened)"] = "SPAM" if np.atleast_1d(hardened[name].predict(x[1:]))[0] else "ham"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True)

with results:
    path = core.OUT_DIR / "table1.csv"
    if path.exists():
        table = pd.read_csv(path)
        attack = accepted(ATTACK_FILE)
        harden = accepted(HARDEN_FILE)
        if len(attack):
            train, test = core.split(core.load_data())
            a, b, c = st.columns(3)
            a.metric("Accepted test paraphrases", f"{len(attack)}/{int(test.y.sum()) * len(core.STYLES)}")
            b.metric("Accepted training paraphrases", f"{len(harden)}/{core.TRAIN_PER_CLASS * len(core.STYLES)}")
            c.metric("Test spam messages covered", attack.id.nunique())
            st.caption("Generation model: " + ", ".join(sorted(attack.model.unique())))
        st.dataframe(table.round(3), hide_index=True)
        cols = [c for c in ["Clean recall", "Attacked recall", "After hardening"] if c in table]
        st.bar_chart(table.set_index("Model")[cols], stack=False)
        style_path = core.OUT_DIR / "by_style.csv"
        if style_path.exists():
            st.subheader("Robustness by paraphrase style")
            styles = pd.read_csv(style_path)
            st.dataframe(styles.round(3), hide_index=True)
    else:
        st.info("Run python run.py clean first.")
