# SMS Spam Detection Using Classical and Quantum Machine Learning

[Open the guide demonstration notes](DEMO.md) · [Compare the extra SVM runs](results/followup/feature_control.csv)

## What is this project about?

We receive different types of SMS messages every day, such as bank notifications, delivery updates, OTPs and promotional messages. Some messages are genuine, while others are sent to deceive the receiver. A spam detection system takes an SMS as input and predicts whether it is spam or a normal message.

The problem is that the same spam message can be written in several different ways. For example, consider these two messages.

**Original message:** Congratulations! You have won a prize. Call NUM to claim it.

**Rewritten message:** A prize has been awarded to you. Please dial NUM to collect it.

Both messages convey the same information and ask the receiver to perform the same action. However, the words used in them are different. A classifier that correctly identifies the first message as spam may fail to identify the second one.

This project studies what happens when a large language model (LLM) rewrites spam messages. We compare ordinary machine learning classifiers with quantum machine learning classifiers to find out which models handle such changes better. We then train the models again with rewritten spam messages and check whether their performance improves.

Here, robustness refers to the ability of a spam filter to continue detecting spam even when the wording of a message changes.

## Objectives

1. Train four classifiers on the same SMS dataset and measure their initial performance.
2. Use an LLM to rewrite spam messages without changing their meaning.
3. Check how many rewritten messages each classifier can still detect as spam.
4. Retrain the classifiers using rewritten spam from the training set and compare the results.

## Dataset used

The dataset is the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection). The copy used in this project was taken from [this GitHub repository](https://github.com/justmarkham/pycon-2016-tutorial/blob/master/data/sms.tsv).

It contains 5,574 SMS messages. Each message has one of two labels.

- **Ham:** A normal message.
- **Spam:** An unwanted or deceptive message.

| Description | Number of messages |
| --- | ---: |
| Ham | 4,827 |
| Spam | 747 |
| Total | 5,574 |
| Duplicate messages removed | 403 |
| Messages after removing duplicates | 5,171 |
| Training set (80%) | 4,136 |
| Test set (20%) | 1,035 |

Duplicate messages were removed before dividing the dataset into training and testing sets. This helps prevent a model from being tested on an identical message that it has already seen during training.

The dataset is included in [data/sms.tsv](data/sms.tsv).

## Which models are used?

There are two classical models and two quantum models.

| Model | What it does |
| --- | --- |
| Logistic Regression | Uses the input features to estimate the probability that a message is spam. |
| Support Vector Machine (SVM) | Learns a decision boundary that separates spam messages from normal messages. |
| Quantum Support Vector Classifier (QSVC) | Uses quantum circuits to calculate similarities between messages, which are then used by a support vector classifier. |
| Variational Quantum Classifier (VQC) | Uses a quantum circuit with adjustable parameters which are optimised during training. |

Logistic Regression and SVM are implemented using scikit-learn. QSVC and VQC are implemented using Qiskit. The quantum circuits use four qubits and run on a simulator, so a physical quantum computer is not required for this project.

## How does the project work?

### 1. Preparing the SMS messages

Before training, the text is converted to lowercase. Website links and numbers are replaced with the words `URL` and `NUM`. This helps the models focus on the wording of a message and allows the LLM to rewrite it without using actual links or phone numbers.

### 2. Converting text into numbers

A machine learning classifier requires numerical input. TF-IDF (Term Frequency-Inverse Document Frequency) is used to represent the importance of words in each message.

The TF-IDF representation can contain thousands of features. Since the quantum circuits use only four qubits, Truncated SVD is used to reduce these features to four numerical values. These values are scaled between 0 and π and supplied to all four classifiers.

### 3. Training the classifiers

A balanced sample of 200 messages is selected from the training set. It contains 100 spam messages and 100 normal messages.

Training quantum circuits takes more computation time, which is why a smaller sample is used. The same sample and the same four features are given to the classical classifiers too, so that the comparison is made under similar conditions.

The trained models are first tested on the original 1,035 test messages. This gives the baseline results.

### 4. Rewriting spam using an LLM

GPT-OSS-120B is used through the Groq API to rewrite each spam message in three styles.

- Plain paraphrasing
- Formal wording
- Casual wording

This step is called a paraphrasing attack because the change in wording may cause the spam filter to miss a message it would normally detect.

The rewrites are checked to make sure that the meaning, requested action and placeholders are preserved. The project uses an automated LLM check along with a sample review.

### 5. Testing the models on rewritten spam

The original trained models are given the rewritten test messages. We compare their predictions with the predictions for the corresponding original messages. This shows how much the change in wording affects each model.

### 6. Improving the models through adversarial training

Rewritten spam from the training set is added to the original training sample, and all four classifiers are trained again.

The models are then tested on the same rewritten test messages used in the previous step. This process is called adversarial training or hardening.

## Results from the first experiment

334 test paraphrases and 254 training paraphrases passed the quality checks and were used in the experiment.

| Model | Initial precision | Initial recall | Initial F1 score |
| --- | ---: | ---: | ---: |
| Logistic Regression | 66.12% | 92.37% | 77.07% |
| SVM | 75.78% | 93.13% | 83.56% |
| QSVC | 63.95% | 83.97% | 72.61% |
| VQC | 24.89% | 90.08% | 39.01% |

These are the results on the original test set. Recall tells us the percentage of actual spam messages that the model correctly detected. Precision tells us how many messages predicted as spam were actually spam. The F1 score considers both measures.

The next table compares recall before and after rewriting, using the same set of accepted paraphrases and their corresponding original messages.

| Model | Before rewriting | After rewriting | After adversarial training |
| --- | ---: | ---: | ---: |
| Logistic Regression | 91.32% | 92.81% | 97.01% |
| SVM | 92.51% | 93.41% | 98.20% |
| QSVC | 82.63% | 81.14% | 96.41% |
| VQC | 89.52% | 83.53% | 89.52% |

The results show that the quantum classifiers lost some recall when the spam messages were rewritten, whereas the classical classifiers maintained their performance. After adversarial training, QSVC showed the largest improvement in recall (15.27 percentage points). SVM gave the highest recall of 98.20% on the rewritten messages.

One important observation is that adversarial training also caused some classifiers to incorrectly mark more normal messages as spam. Recall alone is therefore insufficient to judge the overall performance of a spam detection system.

The complete results, including false-positive rates and comparisons between rewriting styles, can be found in the [results folder](results/README.md). The [project presentation](results/deck_filled.pptx) contains the methodology and experimental results.

## Follow-up experiment

The first experiment showed that adding only rewritten spam could cause the models to mark more normal messages as spam. We carried out a second experiment to study this problem in more detail.

### Checking the rewritten messages again

An independent model called [DeBERTa-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small) was used locally to check the meaning of each accepted rewrite. It compares two pieces of text and estimates whether one implies the other. Each rewrite was compared with its original message in both directions.

We also made two attempts to generate paraphrases for the remaining styles. A further review of 60 new candidates excluded 24 that changed important details or did not match the requested style.

| Set | Requested paraphrases | Accepted after the additional checks | Messages covered |
| --- | ---: | ---: | ---: |
| Test | 393 | 326 | 119 of 131 |
| Training | 300 | 255 | 92 of 100 |

Some paraphrases could not be accepted because the wording or meaning did not meet the checks. The independent model also missed some of the errors identified in the earlier sample review, so an automated check alone cannot confirm that every paraphrase is correct.

### Balanced adversarial training

We compared three training methods using the same test messages.

1. Train on the original balanced sample.
2. Add accepted rewritten spam to the sample.
3. Add the same number of new normal messages as rewritten spam, keeping both classes balanced.

We repeated the comparison with seeds 42, 43 and 44. Seed 42 uses the original training sample. The other two seeds select new samples with replacement from the original balanced sample. All four classifiers were trained using each method, giving 36 model runs in total.

The following table shows the average results across the three seeds.

| Model | Recall with original training | Recall with spam-only hardening | Recall with balanced hardening | False positives with spam-only hardening | False positives with balanced hardening |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 92.43% | 96.11% | 93.46% | 16.30% | 5.79% |
| SVM | 92.84% | 96.93% | 94.27% | 12.35% | 4.31% |
| QSVC | 83.54% | 96.52% | 92.64% | 25.88% | 8.52% |
| VQC | 79.24% | 94.07% | 82.62% | 51.36% | 35.10% |

All recall values in the table refer to LLM-rewritten spam from the accepted test set. Balanced training reduced false positives for every model compared with adding only spam. SVM gave the highest average recall among the balanced models and the lowest average false-positive rate.

The full results, including the variation across seeds, are available in [results/followup](results/followup/README.md).

## How to run the project

You need Python 3.12 and an internet connection to install the libraries. A Groq API key is required only if you want to generate new paraphrases. The existing results can be reproduced using the saved paraphrases.

Clone the repository and open the project folder.

```bash
git clone https://github.com/ravadamanikanta15-design/sms-spam-robustness.git
cd sms-spam-robustness
python -m venv .venv
```

Activate the virtual environment.

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

Install the required libraries.

```bash
pip install numpy pandas scikit-learn "qiskit>=2.0" "qiskit-machine-learning>=0.9" fastapi uvicorn httpx groq python-pptx
```

To generate new paraphrases, copy `.env.example` as `.env` in the project folder and enter your Groq API key in that file.

```text
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
GROQ_JUDGE_MODEL=openai/gpt-oss-120b
```

Run the required stage using one of these commands.

| Command | Purpose |
| --- | --- |
| `python run.py evaluate` | Reproduce the results using saved paraphrases. |
| `python run.py attack --backend groq` | Generate missing test paraphrases and evaluate the models. |
| `python run.py harden --backend groq` | Generate missing training paraphrases and evaluate the hardened models. |
| `python run.py all --backend groq` | Run the complete experiment. |

The saved rewrites are reused when a run is interrupted. Model training can take several minutes, especially for the quantum models.

There is also an option to run Qwen2.5 locally using `python run.py all --backend local`. Install `transformers`, `torch` and `accelerate` first if you want to use this option.

### Run the Next.js dashboard and FastAPI backend

Use Python 3.12 and Node.js 22 with npm. From the project folder, install the Python packages in the active environment, then start the two services.

```bash
pip install -r requirements-followup.txt
cd web
npm ci
npm run build
cd ..
./serve.sh
```

Open http://localhost:8501. Next.js serves the HTML and Tailwind CSS interface and forwards /api requests to FastAPI on 127.0.0.1:8123. Only the web port needs to be shared. The lab opens with a saved SMS pair and measured verdicts so the first example works during model training.

The app has three pages.

- **Try a message** shows what each model says about a message and its reworded version, before and after retraining. Edit either message and click **Run comparison** for new predictions.
- **Results** has graphs and tables for the 36 training runs, the results by writing style and the full TF-IDF SVM control.
- **How it works** explains the data, the split, the quality checks and the limitations.

### Chatbot

The robot button opens **SignalBot**, which answers questions about the result on screen and the study. It needs `GROQ_API_KEY`, and sends your question and the masked SMS to Groq.

The code fills in project numbers and model answers from saved results. The model writes the wording, so an answer can still be wrong. Open **Facts used** to check it. Answers marked **General knowledge** are not checked against the project files.

Saved test examples were generated by GPT-OSS-120B via Groq. The app uses Groq for live rewriting unless local Qwen2.5-1.5B-Instruct weights are available. To enable it, install CPU PyTorch and run the following commands before starting the server.

```bash
pip install "transformers==4.57.6" ctranslate2
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir .model_cache/generator
ct2-transformers-converter --model .model_cache/generator --output_dir .model_cache/qwen-int8 --quantization int8 --copy_files tokenizer.json tokenizer_config.json
python review.py --attempts 0
```

The review command downloads the independent NLI model if needed. To use Groq instead, set `SMS_GENERATOR=groq` and `GROQ_API_KEY` in your local environment. The Groq option sends text with numbers and links masked. Avoid sharing personal details. Saved examples, manual rewrites and classification work without a Groq key.

Use `python check_project.py` while the server is running to verify the simulator, API and saved sample predictions. Include `--generate` to test the active generator.

### Run the follow-up experiment

```bash
pip install -r requirements-followup.txt
python review.py --attempts 2
python followup.py
python reference.py
```

The independent review downloads its language model once and runs on the CPU. The follow-up experiment saves its results in a separate folder, so the first experiment remains available for comparison. With the app running, use `python check_project.py --generate` to also test live rewriting.

## Important files

| File | Purpose |
| --- | --- |
| `core.py` | Data preparation, feature extraction and training the four models |
| `llm.py` | Generating and checking paraphrased messages |
| `run.py` | Running the experiments and calculating results |
| `app.py` | FastAPI inference, rewrite and experiment endpoints |
| `web/app/` | Next.js and Tailwind CSS frontend |
| `chat.py` | Chatbot rules, fact checks and answer cache |
| `serve.sh` | Starts the backend and the frontend together |
| `reference.py` | Full TF-IDF SVM control with matching training samples |
| `fill_ppt.py` | Updating the PowerPoint presentation with results |
| `review.py` | Independent review and targeted paraphrase generation |
| `followup.py` | Repeated experiments and balanced adversarial training |
| `quantum.py` | Batched simulation of the VQC circuit |
| `check_project.py` | API, sample replay and simulation checks |
| `data/sms.tsv` | Original SMS dataset |
| `results/` | Generated paraphrases, evaluation results and presentation |

## Current status

The original experiment, independent automated review, two targeted retry rounds and the repeated experiments with balanced training are complete. The dashboard now uses Next.js, Tailwind CSS and FastAPI.

There are still research limitations to consider. A complete human review of the remaining accepted paraphrases would improve the reliability of the dataset, and some styles remain unavailable after the quality checks. The current study uses a small training sample, English SMS messages from an older dataset and simulated quantum circuits with four qubits. Testing with a larger and more recent dataset, different train-test splits and a physical quantum computer would be useful for future work.

## Reference

Almeida, T. and Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. [DOI: 10.24432/C5CC84](https://doi.org/10.24432/C5CC84). The dataset is available under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/).

Developer and maintainer: [ravadamanikanta15-design](https://github.com/ravadamanikanta15-design)
