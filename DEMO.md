# How to present the project to your guide

Start with the filter failure. Open **Message lab** and reset the first sample. The SMS is labelled spam in the UCI dataset. Its phone numbers and amounts are masked.

1. Read the original and rewritten SMS. Ask the examiner to check whether the offer, cost, deadline and action are the same.
2. Point to the VQC row. The original model calls the first message spam and the rewrite ham. The balanced model flags the rewrite as spam again. The first screen shows saved measurements. Click **Run comparison** to repeat the prediction live using seed 42.
3. Expand **Meaning check**. Explain that changing the meaning would invalidate this comparison. A model score is one check. Seven of eight earlier known semantic failures also passed the automated check. Those failures stayed excluded.
4. Load another sample. Edit the text and use **Generate**. Watch the provider label. The saved experiment used GPT-OSS-120B through Groq. A local installation can use Qwen2.5-1.5B-Instruct for new examples. This produces a new test pair and leaves the recorded study unchanged.
5. Open **Experiments**. Select spam-only training and check rewritten spam recall. Then change the measure to false-positive rate and switch to balanced training. The balanced SVM gives up 2.66 percentage points of recall and reduces false alarms by 8.04 percentage points on average.
6. Compare four input features with full TF-IDF. A four-qubit simulation limits the input representation. A conventional spam filter can use all the features. The added comparison makes this choice visible.
7. Use **Export CSV** to show the 36 main measurements. The nine extra SVM runs are available in [feature_control.csv](results/followup/feature_control.csv). Open **Methodology** for the training sets, model roles and research limitations.

## Questions to prepare for

**What is the GenAI contribution?** The generator creates alternative SMS wordings. Four separate classifiers predict whether the original or rewritten message is spam. A local DeBERTa model checks whether each message implies the other. It does not decide whether a message is spam.

**Why add normal messages?** Adding more spam changes the class balance. With the original seed, 255 spam rewrites plus 255 legitimate training messages give 355 examples per class. The balanced experiment also uses more data, so this comparison cannot isolate the effect of class proportions alone.

**Why use quantum models?** This is a controlled comparison under a four-feature input budget. The recorded experiments favour the classical SVM on the balanced recall and false alarm measures. The project makes no claim of speed-up or advantage on physical quantum hardware.

**What is still uncertain?** Three training seeds share one fixed test split. Several styles from the same SMS are related observations. A future study should have two independent people check each pair, separate near-duplicate campaigns before splitting, and repeat testing on recent Indian SMS in more than one language.
