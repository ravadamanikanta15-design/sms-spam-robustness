# Experiment results

These artifacts contain the measurements from the completed robustness and adversarial training experiment using GPT-OSS-120B via Groq and the deduplicated SMS Spam Collection.

| File | Contents |
| --- | --- |
| [table1.csv](table1.csv) | Clean, attacked and hardened metrics for four classifiers |
| [by_style.csv](by_style.csv) | Clean and attacked recall by paraphrase style |
| [rewrites_test.jsonl](rewrites_test.jsonl) | Generated test-set paraphrases and acceptance decisions |
| [rewrites_train.jsonl](rewrites_train.jsonl) | Generated training-set paraphrases and acceptance decisions |
| [manual_audit.csv](manual_audit.csv) | Sampled semantic review decisions and reasons for rejection |
| [deck_filled.pptx](deck_filled.pptx) | Research presentation with measured results |

The final evaluation used 334 accepted test paraphrases and 254 accepted training paraphrases. Each rewrite retains the dataset row identifier and its style, generator model, judge model and acceptance status. Only accepted rewrites are used for evaluation or hardening.

## Metric definitions

- **Clean precision** — fraction of messages predicted as spam that are actually spam.
- **Clean recall** — fraction of actual spam detected on the full clean test split.
- **Clean F1** — harmonic mean of clean precision and recall.
- **Attacked recall** — fraction of accepted test paraphrases correctly detected as spam.
- **Recall drop** — clean recall on the matched original messages minus attacked recall.
- **Attack success rate** — fraction of previously detected spam paraphrases that evade detection after rewriting.
- **After hardening** — recall on accepted test paraphrases after adversarial training.
- **Recovery** — hardened recall minus attacked recall.
- **False-positive rate** — fraction of legitimate test messages incorrectly predicted as spam, measured for both baseline and hardened models.

Rates are stored as fractions between 0 and 1. Recall drop and recovery may be negative. The matched comparison counts each accepted paraphrase and its original, allowing different styles of one SMS to appear separately.
