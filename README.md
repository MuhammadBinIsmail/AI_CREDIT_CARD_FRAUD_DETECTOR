# AI Credit Card Fraud Detector

A three-layer ensemble system for high-precision credit card fraud detection, combining classical machine learning with LLM-based explanations — built for the Artificial Intelligence course.

**Instructor:** Atif Luqman
**Team:**
- Muhammad Bin Ismail — 24K-0888 (Model Evaluation, Gemini Embeddings, Cosine Similarity, Groq LLaMA, Final Pipeline)
- Adnan Osama — 24K-0598 (Data Loading, EDA, Preprocessing, Train/Test Split)
- Zaid Zubair — 24K-0796 (Random Forest, GridSearchCV, KNN)

## Overview

Financial fraud is hard to catch with rule-based systems: fraudsters constantly change tactics, legitimate transactions vastly outnumber fraudulent ones (extreme class imbalance), and most ML fraud tools act as "black boxes" that flag transactions without explaining why. This project tackles all three problems with a multi-layered ensemble that:

1. Cleans and scales the raw transaction data
2. Trains a **Random Forest** classifier (tuned via `GridSearchCV`) as the primary detector
3. Adds a **K-Nearest Neighbors** model as a neighborhood-based anomaly check
4. Layers in **Gemini embeddings** to catch semantic similarity to known fraud patterns
5. Combines all three into a weighted ensemble score, with the decision threshold tuned to maximize F1
6. Generates a **plain-English explanation** for every verdict using LLaMA 3.1 (via Groq), so the output is a justified alert rather than a bare probability

## Dataset

[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — anonymized transactions from European cardholders, September 2013.

| | |
|---|---|
| Total transactions | 284,807 |
| Fraud cases | 492 (0.172%) |
| Legitimate cases | 284,315 (99.83%) |
| Features | V1–V28 (PCA-transformed) + Amount + Time |
| Missing values | None |

The dataset file (`creditcard.csv`, ~147 MB) is **not included in this repo** since it exceeds GitHub's file size limit. Download it from the link above and place it in the project root before running the pipeline.

### Key EDA findings
- Fraud transactions spike sharply at low amounts (under $200) — fraudsters prefer small, less suspicious charges
- Fraud activity is spiky and irregular across all hours, while legitimate activity follows a smooth daily pattern
- `V14`, `V17`, `V12`, and `V10` show the strongest correlation with the fraud label, and later turn out to be the features the Random Forest relies on most

## System Architecture

```
Raw Transaction Input
        │
Feature Scaling (StandardScaler)
        │
   ┌────┴────┬─────────────┐
Random    KNN         Gemini
Forest  Classifier   Embeddings
(60%)      (20%)        (20%)
   └────┬────┴─────────────┘
Final Score = 0.6×RF + 0.2×KNN + 0.2×Embedding
        │
  FRAUD / LEGIT verdict → Groq LLaMA explanation
```

### 1. Preprocessing & Split
- `Amount` and `Time` are standardized with `StandardScaler`
- 80/20 stratified split (227,845 train / 56,962 test), preserving the 0.172% fraud ratio in both sets, `random_state=42` for reproducibility

### 2. Random Forest (primary classifier)
- Tuned via `GridSearchCV` over `n_estimators` ([100, 200]), `max_depth` ([None, 20, 30]), and `class_weight='balanced'` to counter class imbalance
- 3-fold `StratifiedKFold` cross-validation, scored on F1 (better suited to imbalanced data than accuracy)
- Best result: `n_estimators=200`, `max_depth=None`, CV F1 ≈ 0.87

### 3. KNN (anomaly check)
- Trained on a balanced reference set (all fraud samples + an equal number of legit samples)
- `k=5`, Euclidean distance
- If a new transaction's 5 nearest neighbors are mostly fraud, it gets flagged as suspicious — acting as a cross-check on the Random Forest

### 4. Gemini Embeddings (semantic similarity)
- Each transaction is converted into a short text description of its key features (Amount, V14, V17, V12, V10, etc.)
- Embedded with Google's `gemini-embedding-001` model (768-dimensional vectors)
- Compared via cosine similarity against 20 reference fraud embeddings; the average of the top 5 similarities becomes the transaction's "embedding fraud score"

### 5. Threshold Tuning
- Decision threshold swept from 0.1 to 0.9; the value maximizing F1 score is selected (0.60 in our runs)

### 6. LLM Explanation (Groq + LLaMA 3.1)
- The final verdict, model scores, and top-5 contributing features are passed to LLaMA 3.1-8B via the Groq API
- Returns a concise, jargon-free explanation so non-technical staff can immediately understand why a transaction was flagged

## Results

| Metric | Score |
|---|---|
| F1 Score | 0.85 |
| Precision | 0.87 |
| Recall | 0.84 |
| Fraud caught | 82 / 98 (84%) |
| False alarms | 12–13 / ~56,850 (~0.02%) |
| Best F1 threshold | 0.60 |

The ensemble catches the large majority of real fraud cases while keeping false alarms extremely low relative to the volume of legitimate transactions. `V14` was the single most influential feature in the Random Forest, accounting for ~19% of all split decisions — consistent with the correlation analysis from the EDA stage.

*(Note: exact figures vary slightly run-to-run due to GridSearchCV/train-test randomness and are documented in full in `docs/Project_Report`.)*

## Project Structure

```
AI_CREDIT_CARD_FRAUD_DETECTOR/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── AI_FRAUD_DETECTOR.py       # Main pipeline script
├── models/
│   ├── fraud_rf_model.pkl         # Trained Random Forest
│   ├── fraud_knn_model.pkl        # Trained KNN model
│   └── fraud_scaler.pkl           # StandardScaler for Amount/Time
└── docs/
    ├── Project_Report/            # Full written report (PDF)
    └── Project_Presentation/      # Slide deck (PDF)
```

## Setup & Usage

```bash
# 1. Clone the repo
git clone https://github.com/MuhammadBinIsmail/AI_CREDIT_CARD_FRAUD_DETECTOR.git
cd AI_CREDIT_CARD_FRAUD_DETECTOR

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset
# Download creditcard.csv from Kaggle (link above) and place it in the project root

# 5. Run the pipeline
python src/AI_FRAUD_DETECTOR.py
```

You'll be prompted for a **Gemini API key** and a **Groq API key** at runtime via `getpass` (never hardcoded or stored):
- Gemini API key: https://aistudio.google.com/apikey
- Groq API key: https://console.groq.com/keys

On first run the script trains and saves the Random Forest and KNN models as `.pkl` files; subsequent runs load them from disk instead of retraining. The script ends with an interactive demo where you can pick a transaction index to classify live.

## Future Work

- **Model optimization**: move from a Python script to a production framework (e.g. FastAPI) for real-time transaction monitoring
- **Continuous learning**: feedback loop where analyst-verified flags periodically retrain the model, guarding against concept drift
- **Local processing**: explore lightweight local embedding alternatives to reduce dependency on external cloud APIs and latency
- **Batch analytics**: extend from single-transaction scoring to batch analysis capable of surfacing larger fraud networks

## Libraries Used

- `scikit-learn` — Random Forest, KNN, GridSearchCV, metrics
- `pandas` / `numpy` — data handling
- `matplotlib` / `seaborn` — visualizations
- Google Gemini API — embeddings
- Groq + LLaMA 3.1 — natural language explanations
- `joblib` — model persistence

## Notes

- API keys are entered securely at runtime via `getpass` and are **never** committed to this repository.
- The dataset is excluded from version control (see `.gitignore`) due to GitHub's file size limits — see the Dataset section above for how to obtain it.