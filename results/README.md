# Understanding the Results

This folder contains the messages generated using GPT-OSS-120B, the quality check decisions and the results obtained from training and testing the four classifiers.

## Result files

| File | What it contains |
| --- | --- |
| [table1.csv](table1.csv) | Overall performance of all four classifiers before and after adversarial training |
| [by_style.csv](by_style.csv) | Performance on plain, formal and casual rewrites |
| [rewrites_test.jsonl](rewrites_test.jsonl) | Rewritten spam from the test set |
| [rewrites_train.jsonl](rewrites_train.jsonl) | Rewritten spam used for adversarial training |
| [manual_audit.csv](manual_audit.csv) | Sample review decisions and reasons for rejecting rewrites |
| [deck_filled.pptx](deck_filled.pptx) | Research presentation with experimental results |

The experiment included 334 accepted test paraphrases and 254 accepted training paraphrases. The rewrite files also record the original message, its rewritten version, its style and whether it was accepted.

## How to read the comparison table

Suppose there are 100 spam messages in the test set and a classifier identifies 90 of them correctly. The recall of the classifier is 90%. If the same messages are rewritten and the classifier now identifies only 80 of them, recall has dropped by 10 percentage points.

If the classifier is trained again with rewritten spam and then detects 95 of these messages, its recall after hardening is 95%. It has recovered 15 percentage points compared with its performance after rewriting.

The CSV files store percentages as decimal values. For example, 0.90 represents 90%.

- **Clean precision:** Out of all messages detected as spam, how many are actually spam?
- **Clean recall:** Out of all actual spam messages in the original test set, how many are detected?
- **Clean F1:** A combined measure of precision and recall.
- **Attacked recall:** How many of the accepted rewritten spam messages are detected?
- **Recall drop:** The recall on the original messages corresponding to accepted rewrites minus the recall on those rewrites.
- **Attack success rate:** Out of the spam messages detected before rewriting, how many were missed after rewriting?
- **After hardening:** Recall on the rewritten test messages after training with rewritten spam.
- **Recovery:** The improvement in attacked recall after adversarial training.
- **False-positive rate:** The proportion of normal messages wrongly identified as spam.

When reading the recall drop column, remember that the clean recall column is based on the full original test set. Recall drop is calculated using only the original messages corresponding to the accepted rewrites. Each accepted rewriting style is counted separately.

The results can be reproduced from the main project folder with `python run.py evaluate`.

The [follow-up experiment](followup/README.md) contains the independent review, additional paraphrase attempts, repeated model training and balanced hardening results.
