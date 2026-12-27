# Follow-up Experiment

This experiment continues the original SMS spam detection study with an independent language model check, additional paraphrase attempts, repeated training runs and balanced adversarial training.

## Independent review

The model [cross-encoder/nli-deberta-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small) was run locally using its quantised ONNX model. It returns an entailment probability for each pair of messages. A rewrite passed the independent check when the probability was at least 0.5 in both directions, the placeholders stayed the same and the original review had not rejected it.

All 588 previously accepted paraphrases were checked, together with the eight earlier sample-review rejections. Two rounds of targeted generation were made for missing styles. A further comparison of the 60 newly accepted candidates excluded 24 that failed to preserve details or the requested style.

The resulting dataset contains 326 accepted test paraphrases and 255 accepted training paraphrases. There are still missing styles because all acceptance checks must be satisfied.

The independent model has limitations. It would have accepted seven of the eight previously rejected examples based on its entailment scores alone. Those earlier review decisions were retained. The automatic score should be treated as an additional quality check, and a full human review would be required to establish stronger evidence of semantic equivalence.

## Repeated model training

The experiment uses the same 1,035-message test split and the same original training feature extractor. Seed 42 uses the original 200-message training subsample. Seeds 43 and 44 bootstrap each class from that original sample, selecting 100 messages per class with replacement. This tests sensitivity to the sampling of the available training messages.

For each seed, all four classifiers were trained with three different methods.

- Baseline (200 original messages).
- Spam-only hardening (original messages and accepted spam paraphrases).
- Balanced hardening (the same spam augmentation plus an equal number of previously unused normal messages from the training split).

The quantum models use four qubits. The batched VQC simulation applies the same Qiskit feature map and ansatz, 1024 seeded measurement shots and 150 COBYLA iterations. The original Qiskit VQC and batched version were checked against each other using a small training and prediction sample. All clean metrics for the seed 42 baseline also matched the first experiment exactly.

## Mean performance across three seeds

| Model | Training method | Clean F1 | Attacked recall | False-positive rate |
| --- | --- | ---: | ---: | ---: |
| Logistic Regression | Baseline | 78.63% | 92.43% | 6.19% |
| Logistic Regression | Spam-only | 63.22% | 96.11% | 16.30% |
| Logistic Regression | Balanced | 80.08% | 93.46% | 5.79% |
| SVM | Baseline | 82.86% | 92.84% | 4.54% |
| SVM | Spam-only | 69.28% | 96.93% | 12.35% |
| SVM | Balanced | 84.36% | 94.27% | 4.31% |
| QSVC | Baseline | 67.00% | 83.54% | 9.99% |
| QSVC | Spam-only | 51.69% | 96.52% | 25.88% |
| QSVC | Balanced | 72.68% | 92.64% | 8.52% |
| VQC | Baseline | 34.18% | 79.24% | 43.25% |
| VQC | Spam-only | 34.81% | 94.07% | 51.36% |
| VQC | Balanced | 40.04% | 82.62% | 35.10% |

Balanced hardening reduced the number of normal messages incorrectly detected as spam for all four models compared with spam-only hardening. It also improved the mean attacked recall compared with the original training method for all four classifiers. Spam-only training detected a larger proportion of rewritten spam but also flagged considerably more normal messages.

SVM had the highest mean attacked recall and lowest false-positive rate among the balanced models. QSVC also benefited from balancing. VQC still has a relatively high false-positive rate.

## Files in this folder

| File | Contents |
| --- | --- |
| [coverage.csv](coverage.csv) | Counts of requested, reviewed and accepted paraphrases |
| [rewrites_test.jsonl](rewrites_test.jsonl) | Test paraphrases and independent entailment scores |
| [rewrites_train.jsonl](rewrites_train.jsonl) | Training paraphrases and independent entailment scores |
| [retry_audit.csv](retry_audit.csv) | Additional decisions on newly generated candidates |
| [repeat_results.csv](repeat_results.csv) | Metrics for all 36 training runs |
| [repeat_summary.csv](repeat_summary.csv) | Mean and standard deviation across seeds for each model and method |
| [hardening_comparison.csv](hardening_comparison.csv) | Recall recovery for both hardening methods |
| [experiment.json](experiment.json) | Experiment configuration |
| [checks.json](checks.json) | Quantum simulation and dashboard check results |

Run the independent review with `python review.py --attempts 2` and repeat evaluation with `python followup.py` from the main project directory. The saved paraphrases can be evaluated without a Groq key.

## Feature comparison

We added a separate SVM control to check how feature compression affects the comparison. The same training sets, three seeds, SMS masking and RBF SVM settings were used. The control retains all 3,058 TF-IDF features. The original SVM reduces them to four values and scales those values. Both dimensionality and scaling change, so this is a comparison of the two complete feature pipelines.

| Balanced SVM input | Rewrite recall | False-positive rate | Clean F1 |
| --- | ---: | ---: | ---: |
| Four scaled SVD features | 94.27% | 4.31% | 84.36% |
| Full TF-IDF | 90.59% | 0.66% | 91.96% |

The full TF-IDF model blocked fewer genuine messages and caught a smaller fraction of rewritten spam. Run `python reference.py` to reproduce the [nine control measurements](feature_control.csv).
