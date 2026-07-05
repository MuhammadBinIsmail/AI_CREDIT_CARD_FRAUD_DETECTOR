# Credit Card Fraud Detector
# Course: Artificial Intelligence    Instructor: Atif Luqman
# Muhammad Bin Ismail

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import time
import joblib
import getpass

warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, ConfusionMatrixDisplay
)

from google import genai

print('All libraries imported successfully.')


print('\n' + '=' * 60)
print('  DATA LOADING')
print('=' * 60)

CSV_PATH = 'creditcard.csv'

df = pd.read_csv(CSV_PATH)
print(f'Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns')
print(f'Fraud cases   : {df["Class"].sum():,}  ({df["Class"].mean()*100:.3f}% of total)')
print(f'Legit cases   : {(df["Class"]==0).sum():,}')

print('─' * 60)
print('  Data loading done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('  EDA & PREPROCESSING')
print('=' * 60)

print('\nDataset shape:', df.shape)
missing = df.isnull().sum().sum()
print(f'Missing values: {missing}')
print('Data types:\n', df.dtypes.value_counts())

fig, ax = plt.subplots(figsize=(5, 3))
class_counts = df['Class'].value_counts()
ax.bar(['Legit (0)', 'Fraud (1)'], class_counts.values,
       color=['steelblue', 'tomato'], edgecolor='black')
ax.set_title('Transaction Class Distribution')
ax.set_ylabel('Count')
for i, v in enumerate(class_counts.values):
    ax.text(i, v + 500, f'{v:,}', ha='center', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df[df['Class']==0]['Amount'], bins=50, color='steelblue', alpha=0.7, label='Legit', density=True)
axes[0].hist(df[df['Class']==1]['Amount'], bins=50, color='tomato',    alpha=0.7, label='Fraud', density=True)
axes[0].set_title('Transaction Amount Distribution')
axes[0].set_xlabel('Amount')
axes[0].set_ylabel('Density')
axes[0].legend()
axes[0].set_xlim(0, 1000)
axes[1].hist(df[df['Class']==0]['Time'], bins=50, color='steelblue', alpha=0.7, label='Legit', density=True)
axes[1].hist(df[df['Class']==1]['Time'], bins=50, color='tomato',    alpha=0.7, label='Fraud', density=True)
axes[1].set_title('Transaction Time Distribution')
axes[1].set_xlabel('Time (seconds)')
axes[1].set_ylabel('Density')
axes[1].legend()
plt.suptitle('EDA: Amount and Time by Transaction Class', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

correlations = df.corr()['Class'].drop('Class').abs().sort_values(ascending=False)
top_corr = correlations.head(10)
fig, ax = plt.subplots(figsize=(8, 4))
colors = ['tomato' if correlations[f] > 0 else 'steelblue' for f in top_corr.index]
ax.barh(top_corr.index[::-1], top_corr.values[::-1], color=colors[::-1], edgecolor='black')
ax.set_title('Top 10 Features Correlated with Fraud')
ax.set_xlabel('Absolute Correlation with Class')
plt.tight_layout()
plt.show()
print('Key insight: V14, V17, V12, V10 are most correlated with fraud.')

scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])
df.drop(columns=['Amount', 'Time'], inplace=True)
print('Scaling complete. Current columns:', list(df.columns))

print('─' * 60)
print('  EDA & Preprocessing done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('  TRAIN / TEST SPLIT')
print('=' * 60)

X = df.drop(columns=['Class'])
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f'Training set : {X_train.shape[0]:,} samples')
print(f'Testing set  : {X_test.shape[0]:,} samples')
print(f'Fraud in train: {y_train.sum():,} | Fraud in test: {y_test.sum():,}')

print('─' * 60)
print('  Train / Test Split done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('  RANDOM FOREST + GRIDSEARCHCV')
print('=' * 60)

if os.path.exists('fraud_rf_model.pkl') and os.path.exists('fraud_knn_model.pkl'):
    print('\nSaved models found — loading from disk (skipping retraining)...')
    best_rf = joblib.load('fraud_rf_model.pkl')
    knn     = joblib.load('fraud_knn_model.pkl')
    print('Models loaded successfully.')
else:
    print('\nNo saved models found — training from scratch...')

    param_grid = {
        'n_estimators' : [100, 200],
        'max_depth'    : [None, 20, 30],
        'class_weight' : ['balanced']
    }

    rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator  = rf_base,
        param_grid = param_grid,
        cv         = cv,
        scoring    = 'f1',
        verbose    = 1,
        n_jobs     = -1
    )

    print('Starting GridSearchCV — this may take 3-8 minutes...')
    grid_search.fit(X_train, y_train)

    print(f'\nBest parameters : {grid_search.best_params_}')
    print(f'Best CV F1 score: {grid_search.best_score_:.4f}')

    best_rf = grid_search.best_estimator_
    print(f'Best model: {best_rf.n_estimators} trees, max_depth={best_rf.max_depth}')


    print('\n' + '=' * 60)
    print('  KNN ANOMALY CHECK')
    print('=' * 60)

    fraud_samples = X_train[y_train == 1]
    legit_samples = X_train[y_train == 0].sample(n=len(fraud_samples), random_state=42)

    X_knn_ref = pd.concat([fraud_samples, legit_samples])
    y_knn_ref = pd.concat([
        y_train[y_train == 1],
        y_train[y_train == 0].sample(n=len(fraud_samples), random_state=42)
    ])

    knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)
    knn.fit(X_knn_ref, y_knn_ref)
    print(f'KNN trained on {len(X_knn_ref):,} reference samples')

    print('─' * 60)
    print('  KNN Anomaly Check done successfully.')
    print('─' * 60)


    print('\n' + '=' * 60)
    print('  SAVING MODELS')
    print('=' * 60)

    joblib.dump(best_rf, 'fraud_rf_model.pkl')
    joblib.dump(knn,     'fraud_knn_model.pkl')
    joblib.dump(scaler,  'fraud_scaler.pkl')
    print('Models saved: fraud_rf_model.pkl, fraud_knn_model.pkl, fraud_scaler.pkl')

    print('─' * 60)
    print('  Models saved successfully.')
    print('─' * 60)

print('─' * 60)
print('  Random Forest + GridSearchCV done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('  KNN WEIGHTED VOTING')
print('=' * 60)

if not ('X_knn_ref' in dir()):
    fraud_samples = X_train[y_train == 1]
    legit_samples = X_train[y_train == 0].sample(n=len(fraud_samples), random_state=42)
    X_knn_ref = pd.concat([fraud_samples, legit_samples])
    y_knn_ref = pd.concat([
        y_train[y_train == 1],
        y_train[y_train == 0].sample(n=len(fraud_samples), random_state=42)
    ])
    knn = joblib.load('fraud_knn_model.pkl')

rf_probs  = best_rf.predict_proba(X_test)[:, 1]
knn_probs = knn.predict_proba(X_test)[:, 1]

combined_probs_rf_knn = (0.7 * rf_probs) + (0.3 * knn_probs)
y_pred_combined = (combined_probs_rf_knn >= 0.5).astype(int)

print(f'\nCombined (RF + KNN) predictions generated.')
print(f'Predicted fraud cases: {y_pred_combined.sum():,}')

print('─' * 60)
print('  KNN Weighted Voting done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('  EVALUATION & VISUALIZATIONS')
print('=' * 60)

print('\n' + '=' * 55)
print('CLASSIFICATION REPORT  (Random Forest + KNN ensemble)')
print('=' * 55)
print(classification_report(y_test, y_pred_combined, target_names=['Legit', 'Fraud']))

f1   = f1_score(y_test, y_pred_combined)
prec = precision_score(y_test, y_pred_combined)
rec  = recall_score(y_test, y_pred_combined)
print(f'Summary -> F1: {f1:.4f}  |  Precision: {prec:.4f}  |  Recall: {rec:.4f}')

cm = confusion_matrix(y_test, y_pred_combined)
fig, ax = plt.subplots(figsize=(5, 4))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Legit', 'Fraud'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title('Confusion Matrix — RF + KNN Ensemble')
plt.tight_layout()
plt.show()

tn, fp, fn, tp = cm.ravel()
print(f'True Negatives  (legit correctly ignored): {tn:,}')
print(f'False Positives (legit wrongly flagged)  : {fp:,}')
print(f'False Negatives (fraud we missed)        : {fn:,}')
print(f'True Positives  (fraud correctly caught) : {tp:,}')

importances   = best_rf.feature_importances_
feature_names = X.columns
indices = np.argsort(importances)[::-1][:15]
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(range(15), importances[indices], color='steelblue', edgecolor='black')
ax.set_xticks(range(15))
ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
ax.set_title('Top 15 Features — Random Forest Importance')
ax.set_ylabel('Importance Score')
plt.tight_layout()
plt.show()

thresholds_to_try = np.arange(0.1, 0.9, 0.05)
f1_scores, precisions, recalls = [], [], []
for t in thresholds_to_try:
    preds = (combined_probs_rf_knn >= t).astype(int)
    f1_scores.append(f1_score(y_test, preds, zero_division=0))
    precisions.append(precision_score(y_test, preds, zero_division=0))
    recalls.append(recall_score(y_test, preds, zero_division=0))

best_idx       = np.argmax(f1_scores)
best_threshold = thresholds_to_try[best_idx]
BEST_THRESHOLD = best_threshold

y_pred_tuned = (combined_probs_rf_knn >= BEST_THRESHOLD).astype(int)
print(f'Best threshold for F1 : {best_threshold:.2f}')
print(f'At this threshold -> F1: {f1_scores[best_idx]:.4f} | '
      f'Precision: {precisions[best_idx]:.4f} | Recall: {recalls[best_idx]:.4f}')

print('─' * 60)
print('  Evaluation & Visualizations done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('  GEMINI EMBEDDINGS')
print('=' * 60)

GEMINI_API_KEY = getpass.getpass('\nPaste your Gemini API key and press Enter: ')
client = genai.Client(api_key=GEMINI_API_KEY)
print('Gemini API key set.')

GROQ_API_KEY = getpass.getpass('Paste your Groq API key and press Enter: ')
print('Groq API key set.')


def transaction_to_text(row: pd.Series) -> str:
    parts = [f"Amount={row.get('Amount_scaled', 0):.2f}"]
    for col in ['V14', 'V17', 'V12', 'V10', 'V11', 'V4', 'V3']:
        if col in row.index:
            parts.append(f"{col}={row[col]:.2f}")
    return 'Transaction: ' + ', '.join(parts)


def get_embedding(text: str) -> list:
    result = client.models.embed_content(
        model='gemini-embedding-001',
        contents=text
    )
    return result.embeddings[0].values


def cosine_similarity(vec_a: list, vec_b: list) -> float:
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def embedding_fraud_score(transaction_row: pd.Series) -> float:
    text = transaction_to_text(transaction_row)
    emb  = get_embedding(text)
    similarities = [cosine_similarity(emb, ref) for ref in fraud_embeddings]
    top5  = sorted(similarities, reverse=True)[:5]
    score = float(np.mean(top5))
    score = (score + 1) / 2
    return round(score, 4)


FRAUD_SAMPLE_SIZE = 20
fraud_rows  = X_train[y_train == 1].sample(n=FRAUD_SAMPLE_SIZE, random_state=42)
fraud_texts = [transaction_to_text(row) for _, row in fraud_rows.iterrows()]

print(f'Embedding {FRAUD_SAMPLE_SIZE} reference fraud transactions...')
fraud_embeddings = [get_embedding(t) for t in fraud_texts]
print('Reference fraud embeddings ready.')

EVAL_SAMPLE = 10
fraud_eval_rows = X_test[y_test == 1].sample(n=EVAL_SAMPLE, random_state=42)
legit_eval_rows = X_test[y_test == 0].sample(n=EVAL_SAMPLE, random_state=42)

print(f'Computing embedding scores for {EVAL_SAMPLE} fraud and {EVAL_SAMPLE} legit transactions...')
fraud_emb_scores = [embedding_fraud_score(row) for _, row in fraud_eval_rows.iterrows()]
legit_emb_scores = [embedding_fraud_score(row) for _, row in legit_eval_rows.iterrows()]

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(EVAL_SAMPLE)
ax.bar(x - 0.2, fraud_emb_scores, width=0.4, color='tomato',    label='Fraud', edgecolor='black')
ax.bar(x + 0.2, legit_emb_scores, width=0.4, color='steelblue', label='Legit', edgecolor='black')
ax.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Threshold = 0.5')
ax.set_xlabel('Transaction Sample Index')
ax.set_ylabel('Embedding Fraud Score')
ax.set_title('Gemini Embedding Scores: Fraud vs Legit Transactions')
ax.legend()
ax.set_ylim(0, 1)
plt.tight_layout()
plt.show()

print(f'Average fraud embedding score : {np.mean(fraud_emb_scores):.4f}')
print(f'Average legit embedding score : {np.mean(legit_emb_scores):.4f}')

print('─' * 60)
print('  Gemini Embeddings done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('  LLM EXPLANATION SETUP')
print('=' * 60)

def get_top_features(transaction_row: pd.Series, model, top_n: int = 5) -> dict:
    importances   = model.feature_importances_
    feature_names = transaction_row.index.tolist()
    feature_info  = {
        name: {
            'importance': round(float(importances[i]), 4),
            'value': round(float(transaction_row[name]), 3)
        }
        for i, name in enumerate(feature_names)
    }
    return dict(sorted(feature_info.items(), key=lambda x: x[1]['importance'], reverse=True)[:top_n])


def generate_explanation(transaction_row, prediction, rf_prob, emb_score, top_features):
    from groq import Groq

    label = 'FRAUDULENT' if prediction == 1 else 'LEGITIMATE'
    feature_lines = '\n'.join([
        f"  - {name}: value={info['value']}, importance={info['importance']}"
        for name, info in top_features.items()
    ])
    prompt = f"""You are a fraud analyst AI assistant.
A credit card transaction has been classified as: {label}
Scores:
  - Random Forest fraud probability : {rf_prob:.2%}
  - Embedding similarity to fraud   : {emb_score:.2%}
Top contributing features:
{feature_lines}
Write 2-3 plain-English sentences explaining why. No jargon. Be concise."""

    for attempt in range(3):
        try:
            groq_client = Groq(api_key=GROQ_API_KEY)
            response = groq_client.chat.completions.create(
                model='llama-3.1-8b-instant',
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=150,
                temperature=0.3
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if '429' in str(e) and attempt < 2:
                print(f'Rate limit hit. Waiting 35 seconds before retry {attempt+2}/3...')
                time.sleep(35)
            else:
                return f'Explanation unavailable: {str(e)[:80]}'

print('LLM explanation functions defined.')

print('─' * 60)
print('  LLM Explanation Setup done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('  FINAL PREDICTION PIPELINE')
print('=' * 60)

def predict_transaction(transaction_row: pd.Series, verbose: bool = True) -> dict:
    rf_prob     = float(best_rf.predict_proba([transaction_row])[0][1])
    knn_prob    = float(knn.predict_proba([transaction_row])[0][1])
    emb_score   = embedding_fraud_score(transaction_row)
    final_score = (0.6 * rf_prob) + (0.2 * knn_prob) + (0.2 * emb_score)
    prediction  = 1 if final_score >= BEST_THRESHOLD else 0

    top_features = get_top_features(transaction_row, best_rf)
    explanation  = generate_explanation(transaction_row, prediction, rf_prob, emb_score, top_features)

    result = {
        'prediction'  : 'FRAUD' if prediction == 1 else 'LEGIT',
        'rf_prob'     : rf_prob,
        'knn_prob'    : knn_prob,
        'emb_score'   : emb_score,
        'final_score' : final_score,
        'explanation' : explanation
    }

    if verbose:
        verdict = '*** FRAUD DETECTED ***' if prediction == 1 else '--- LEGITIMATE ---'
        print('=' * 60)
        print(f'  VERDICT: {verdict}')
        print('=' * 60)
        print(f'  Random Forest probability  : {rf_prob:.2%}')
        print(f'  KNN probability            : {knn_prob:.2%}')
        print(f'  Embedding similarity score : {emb_score:.2%}')
        print(f'  Final combined score       : {final_score:.2%}')
        print(f'  Decision threshold used    : {BEST_THRESHOLD:.2f}')
        print()
        print('  WHY THIS VERDICT:')
        print(f'  {explanation}')
        print('=' * 60)

    return result


fraud_idx = y_test[y_test == 1].index[0]
print('\nTesting on a KNOWN FRAUD transaction:')
print('-' * 60)
result_fraud = predict_transaction(X_test.loc[fraud_idx])

legit_idx = y_test[y_test == 0].index[0]
print('\nTesting on a KNOWN LEGIT transaction:')
print('-' * 60)
result_legit = predict_transaction(X_test.loc[legit_idx])

print('─' * 60)
print('  Final Prediction Pipeline done successfully.')
print('─' * 60)


print('\n' + '=' * 60)
print('         INTERACTIVE FRAUD DETECTOR DEMO')
print('=' * 60)

fraud_indices = list(y_test[y_test == 1].index[:5])
legit_indices = list(y_test[y_test == 0].index[:5])

print(f'Total transactions available : {len(X_test):,}')
print()
print('  CATEGORY 1 — KNOWN FRAUD TRANSACTIONS')
print('  ' + '-' * 40)
for i, idx in enumerate(fraud_indices):
    print(f'  Option {i+1}  →  Index: {idx}  (Known Fraud)')
print()
print('  CATEGORY 2 — KNOWN LEGITIMATE TRANSACTIONS')
print('  ' + '-' * 40)
for i, idx in enumerate(legit_indices):
    print(f'  Option {i+6}  →  Index: {idx}  (Known Legit)')
print('=' * 60)
print()
print('  Enter an index number from above to test.')
print('  The system will predict FRAUD or LEGIT for that transaction.')
print()

try:
    idx = int(input('Enter index number (or press Enter to skip): '))
    if idx not in X_test.index:
        print(f'\nIndex {idx} not found in test set.')
        print(f'Please choose from the options shown above.')
    else:
        if idx in fraud_indices:
            print(f'\nYou selected a KNOWN FRAUD transaction (index {idx})')
        elif idx in legit_indices:
            print(f'\nYou selected a KNOWN LEGIT transaction (index {idx})')
        elif y_test.loc[idx] == 1:
            print(f'\nYou selected a FRAUD transaction (index {idx})')
        else:
            print(f'\nYou selected a LEGIT transaction (index {idx})')
        print('-' * 60)
        predict_transaction(X_test.loc[idx])
except (ValueError, KeyError):
    print('Skipped interactive demo.')

print('\nDone. All sections completed successfully.')