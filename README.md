# SMS Spam Detection Robustness — Classical vs. Quantum Machine Learning

A research project that compares how classical and quantum machine learning classifiers detect SMS spam when a large language model (LLM) changes the wording of spam messages while preserving their meaning.

The project also investigates whether adversarial training, which adds paraphrased spam to the training data, makes each classifier more robust.

**Developer and maintainer:** [ravadamanikanta15-design](https://github.com/ravadamanikanta15-design)

## Research questions

1. How does LLM-generated paraphrasing affect spam detection recall for classical and quantum classifiers?
2. How much of the lost recall can adversarial training recover?
3. What happens to the false-positive rate after hardening?

## Models and tools

| Classifier | Family | Implementation |
| --- | --- | --- |
| Logistic Regression | Classical | scikit-learn |
| Support Vector Machine (SVM) | Classical | RBF kernel, scikit-learn |
| Quantum Support Vector Classifier (QSVC) | Quantum | Qiskit fidelity statevector kernel |
| Variational Quantum Classifier (VQC) | Quantum | Qiskit circuit, COBYLA optimizer |

The quantum classifiers use four simulated qubits. GPT-OSS-120B, accessed through the Groq API, generates and automatically evaluates paraphrases. The application also supports an optional local Qwen2.5 model.

## Dataset

The project uses the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection) by Tiago Almeida and José María Gómez Hidalgo, obtained from the [justmarkham GitHub dataset copy](https://github.com/justmarkham/pycon-2016-tutorial/blob/master/data/sms.tsv).

| Dataset statistic | Count |
| --- | ---: |
| Original SMS messages | 5,574 |
| Original ham (legitimate messages) | 4,827 |
| Original spam | 747 |
| Exact duplicate texts removed | 403 |
| Unique messages | 5,171 |
| Training split | 4,136 |
| Test split | 1,035 |
| Spam messages in test split | 131 |
| Balanced training subsample | 200 (100 ham, 100 spam) |

The original data is available in [data/sms.tsv](data/sms.tsv). Identical messages are removed before a stratified 80:20 split to prevent exact duplicates from crossing the training and test sets.

## Experiment workflow

1. **Preprocessing** — mask URLs and numeric strings and lowercase text for feature extraction.
2. **Feature extraction** — fit TF-IDF and four-component truncated SVD on the training split, then scale features to the range [0, π].
3. **Baseline training** — train all four classifiers on the same balanced 200-message subsample.
4. **Paraphrasing** — rewrite spam messages in plain, formal and casual styles using GPT-OSS-120B.
5. **Quality validation** — check placeholders, reject changes in meaning or requested action, and review a sample of rewrites manually.
6. **Robustness evaluation** — compare clean and paraphrased predictions on matched test messages.
7. **Adversarial training** — augment the training subsample with accepted training paraphrases and retrain all four classifiers using the existing features.
8. **Final comparison** — measure attacked recall, recovery and false-positive rates.

## Experimental results

The following results were measured using the deduplicated dataset and real LLM-generated paraphrases.

| Model | Clean precision | Clean recall | Clean F1 | Attacked recall | Hardened recall | Recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 66.12% | 92.37% | 77.07% | 92.81% | 97.01% | +4.19 pp |
| SVM | 75.78% | 93.13% | 83.56% | 93.41% | 98.20% | +4.79 pp |
| QSVC | 63.95% | 83.97% | 72.61% | 81.14% | 96.41% | +15.27 pp |
| VQC | 24.89% | 90.08% | 39.01% | 83.53% | 89.52% | +5.99 pp |

*pp = percentage points. Clean recall is evaluated on the full clean test split. Recall drop in the detailed results uses the paired subset of messages that have accepted paraphrases.*

- 334 of 393 possible test paraphrases were accepted.
- 254 of 300 possible training paraphrases were accepted.
- A sampled semantic audit reviewed 24 rewrites and excluded eight failures.
- QSVC showed the largest recall recovery after hardening (15.27 percentage points).
- SVM achieved the highest clean F1 and hardened recall.
- Hardening increased false-positive rates for Logistic Regression, SVM and QSVC, illustrating the trade-off between catching more spam and incorrectly flagging legitimate messages.

See [results/table1.csv](results/table1.csv) for all metrics, [results/by_style.csv](results/by_style.csv) for style-level comparisons, and the [research presentation](results/deck_filled.pptx) for the experimental design.

## Project structure

```text
.
├── app.py                 # Streamlit dashboard for comparing predictions
├── core.py                # Dataset, preprocessing, features and classifiers
├── llm.py                 # Groq and local LLM backends, rewrite validation
├── run.py                 # Experiment pipeline and evaluation
├── dotenv_min.py          # Environment variable loader
├── fill_ppt.py            # Updates the presentation with measured results
├── requirements.txt       # Python dependencies
├── .env.example           # API configuration template
├── data/
│   └── sms.tsv            # SMS Spam Collection
└── results/
    ├── rewrites_test.jsonl
    ├── rewrites_train.jsonl
    ├── manual_audit.csv
    ├── table1.csv
    ├── by_style.csv
    └── deck_filled.pptx
```

## Getting started

Python 3.12 is recommended. The experiment runs on a CPU; the quantum circuits are simulated.

### 1. Clone and install

```bash
git clone https://github.com/ravadamanikanta15-design/sms-spam-robustness.git
cd sms-spam-robustness
python3.12 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn 'qiskit>=2.0' 'qiskit-machine-learning>=0.9' streamlit groq python-pptx
```

On Windows, activate the virtual environment with `.venv\Scripts\activate`.

The full `requirements.txt` also lists the optional local model dependencies (`transformers`, `torch` and `accelerate`).

### 2. Configure the LLM

Copy the environment template.

```bash
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env` to your own API key. The default model is `openai/gpt-oss-120b`. The generation and judging models can be configured separately with `GROQ_MODEL` and `GROQ_JUDGE_MODEL`.

An API key is required for new Groq-generated rewrites. The saved paraphrases can be evaluated without an API key.

### 3. Run the experiment

```bash
# Reproduce the evaluation using the existing saved paraphrases
python run.py evaluate

# Generate missing test paraphrases and evaluate
python run.py attack --backend groq

# Generate missing training paraphrases and evaluate hardening
python run.py harden --backend groq

# Run the complete pipeline
python run.py all --backend groq
```

The pipeline caches accepted paraphrases so interrupted runs can resume. Evaluating all models may take several minutes, particularly the VQC. To create a fresh experiment, back up the existing result files before starting with an empty rewrite cache.

For optional local generation, install `transformers torch accelerate` and run `python run.py all --backend local`. The local backend defaults to `Qwen/Qwen2.5-1.5B-Instruct`.

### 4. Launch the dashboard

```bash
streamlit run app.py
```

The dashboard supports comparing an original and reworded message across all four classifiers, displaying hardened predictions and viewing the experimental results. Its first load trains the models and may take several minutes.

### 5. Update the presentation

```bash
python fill_ppt.py results/deck_filled.pptx
```

## Project status and remaining work

| Phase | Status |
| --- | --- |
| Dataset collection, cleaning and splitting | Complete |
| Feature extraction and baseline model training | Complete |
| LLM paraphrase generation and sampled validation | Complete |
| Adversarial robustness evaluation | Complete |
| Adversarial training and final results | Complete |
| Research presentation | Updated |
| End-to-end Streamlit dashboard testing | Pending |

Further research work includes:

- Expand semantic validation to all accepted paraphrases, preferably using an independent judge or human annotators.
- Improve paraphrase coverage across all three styles for the messages whose rewrites did not pass validation.
- Repeat experiments across several random seeds and report confidence intervals.
- Explore hardening with balanced augmentation to reduce false positives.
- Test the influence of the four-component feature representation and evaluate on a more recent SMS dataset.

## Limitations

The study uses an older English-language dataset, a small balanced training subsample and simulated four-qubit circuits. The generation and automated judging stages used the same LLM in the recorded experiment. The sampled audit detected semantic failures, so the results should be interpreted in light of the incomplete independent review and paraphrase coverage. Quantum results do not establish an advantage on real quantum hardware.

## Dataset attribution

Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5CC84](https://doi.org/10.24432/C5CC84).

The original dataset is distributed under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).
