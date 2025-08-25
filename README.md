# ❓ Duplicate Question Detection on Quora Pairs (Baseline vs Siamese BiLSTM)

This project builds a **duplicate question detection system** using the [Quora Question Pairs dataset](https://www.kaggle.com/datasets/quora/question-pairs-dataset/data). The goal is to determine whether two questions have the same meaning.

We start with a **baseline model** using spaCy embeddings and Logistic Regression, and then develop a **Siamese BiLSTM neural network** with pretrained embeddings. The progression demonstrates how deep sequence models outperform shallow baselines on semantic similarity tasks.

---

## 📊 Dataset

- **Source**: Quora Question Pairs (QQP) dataset (~400k labeled pairs)  
- **Columns**: `id, qid1, qid2, question1, question2, is_duplicate`  
- **Class balance**: ~27% duplicates vs 73% non-duplicates  
- **Preprocessing**:
  - Light text cleaning (strip, normalize quotes)  
  - Stratified train/val/test split (10% val, 10% test)  
  - No TF-IDF, no LLMs — focus on **core NLP fundamentals**

---

## 🛠️ Approach

### 1. Exploratory Data Analysis (EDA)

- Label balance visualization  
- Length histograms (chars/tokens)  
- Lemma-based Jaccard overlap by class  
- Duplicate quirks (exact same text, swapped pairs)  
- Confusion matrix and calibration plots for model outputs  

### 2. Baseline Model

- **Sentence representation**: averaged spaCy word embeddings (`en_core_web_md`)  
- **Pair features**: cosine similarity, L1 distance, Hadamard product, abs-diff, norm ratios  
- **Classifier**: Logistic Regression (class-weighted)  
- **Results**:  
  - Accuracy: ~0.63  
  - ROC-AUC: ~0.68  
  - PR-AUC: ~0.49  

### 3. Neural Model: Siamese BiLSTM

- **Tokenizer**: custom vocab (~60k), padded to length 48  
- **Embeddings**: initialized with spaCy vectors, OOV words randomized  
- **Encoder**: shared BiLSTM → final hidden states concatenated  
- **Comparison**: |h1 – h2| and h1 ⊙ h2 (abs diff + elementwise product)  
- **Classifier**: MLP (128 units → sigmoid)  
- **Results**:  
  - Accuracy: ~0.82  
  - ROC-AUC: ~0.90  
  - PR-AUC: ~0.83  

---

## 📈 Results Summary

| Model                          | Accuracy | ROC-AUC | PR-AUC |
|--------------------------------|----------|---------|--------|
| Logistic Regression (baseline) | ~0.63    | ~0.68   | ~0.49  |
| Siamese BiLSTM (PyTorch)       | ~0.82    | ~0.90   | ~0.83  |

- Clear performance gain by moving from shallow averaged embeddings → deep sequence encoder  
- Demonstrates importance of capturing **word order & context** in semantic similarity  

---

## 📂 Artifacts

Outputs are saved under `reports/`:
- `baseline_metrics.json`, `siamese_nn_metrics.json`  
- `*_predictions.csv` with probabilities + predictions  
- Confusion matrix, ROC, PR, calibration plots  
- Saved models in `reports/models/`:  
  - `baseline_logreg.joblib` + `baseline_config.json`  
  - `siamese_bilstm.pt` (PyTorch checkpoint), vocab mappings, embedding matrix  

---

## 🚀 How to Run

1. Clone the repo and install requirements:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_md
   ```

2. Run the notebook: `Duplicate_Question_Detection.ipynb`  
   - Edit `CSV_PATH` to point to your Quora Question Pairs dataset  
   - Execute each section step-by-step (EDA → Baseline → BiLSTM → Evaluation)

---

## 🔮 Next Steps

- Fine-tune embeddings instead of freezing  
- Try Siamese CNN (faster) or hybrid attention-based models  
- Add a Streamlit demo for interactive testing  
- Experiment with domain transfer (e.g., FAQ or customer support datasets)

---

## ✨ Key Takeaways

- Always establish a **baseline** before jumping to deep learning  
- EDA reveals dataset quirks (duplicates, imbalance)  
- Siamese architectures are powerful for semantic similarity  
- A full pipeline (EDA → features → baseline → deep model → evaluation → saving artifacts) makes this project **portfolio-ready**

---

## 📄 License

This project is released under the MIT License.
