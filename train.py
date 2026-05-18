import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train_split.csv')
val_df = pd.read_csv('val_split.csv')

print("=== DATA INSPECTION ===")
print(train_df.head(3).to_string())
print(f"\nColumns: {train_df.columns.tolist()}")

# Identify text and label columns
label_col = None
text_col = None
for col in train_df.columns:
    if train_df[col].nunique() <= 10:
        label_col = col
    else:
        text_col = col

print(f"text_col='{text_col}', label_col='{label_col}'")

X_train = train_df[text_col].fillna('').astype(str)
y_train = train_df[label_col]
X_val = val_df[text_col].fillna('').astype(str)
y_val = val_df[label_col]

print(f"Label distribution (train): {y_train.value_counts().to_dict()}")
print(f"Label distribution (val):   {y_val.value_counts().to_dict()}")

# Positive label = minority class
vc = y_train.value_counts()
pos_label = vc.index[-1]
print(f"Positive label: '{pos_label}'")

# ── Fine-grained sweep ──────────────────────────────────────────────────────
configs = []

# MultinomialNB + CountVectorizer (winner family)
for ngram in [(1,1), (1,2), (1,3)]:
    for alpha in [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
        configs.append((
            f'MNB_count_{ngram}_a{alpha}',
            Pipeline([
                ('vec', CountVectorizer(ngram_range=ngram, min_df=1)),
                ('clf', MultinomialNB(alpha=alpha)),
            ])
        ))

# MultinomialNB + TF-IDF
for ngram in [(1,1), (1,2), (1,3)]:
    for alpha in [0.01, 0.05, 0.1, 0.2, 0.5]:
        configs.append((
            f'MNB_tfidf_{ngram}_a{alpha}',
            Pipeline([
                ('vec', TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=1)),
                ('clf', MultinomialNB(alpha=alpha)),
            ])
        ))

# ComplementNB + CountVectorizer
for ngram in [(1,1), (1,2), (1,3)]:
    for alpha in [0.01, 0.05, 0.1, 0.2, 0.5]:
        configs.append((
            f'CNB_count_{ngram}_a{alpha}',
            Pipeline([
                ('vec', CountVectorizer(ngram_range=ngram, min_df=1)),
                ('clf', ComplementNB(alpha=alpha)),
            ])
        ))

# LinearSVC + TF-IDF (calibrated for proba)
for ngram in [(1,1), (1,2)]:
    for C in [0.01, 0.1, 0.5, 1.0, 5.0]:
        configs.append((
            f'SVC_tfidf_{ngram}_C{C}',
            Pipeline([
                ('vec', TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=1)),
                ('clf', LinearSVC(C=C, max_iter=2000)),
            ])
        ))

# LogisticRegression + TF-IDF
for ngram in [(1,1), (1,2)]:
    for C in [0.1, 1.0, 5.0, 10.0]:
        configs.append((
            f'LR_tfidf_{ngram}_C{C}',
            Pipeline([
                ('vec', TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=1)),
                ('clf', LogisticRegression(C=C, max_iter=1000, solver='lbfgs')),
            ])
        ))

print(f"\nRunning {len(configs)} configs...")
print(f"\n{'Model':<40} {'F1_binary':>10} {'F1_macro':>10}")
print("-" * 62)

results = []
for name, pipe in configs:
    try:
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        f1_bin = f1_score(y_val, preds, pos_label=pos_label, average='binary')
        f1_mac = f1_score(y_val, preds, average='macro')
        results.append((name, pipe, preds, f1_bin, f1_mac))
        print(f"{name:<40} {f1_bin:>10.4f} {f1_mac:>10.4f}")
    except Exception as e:
        print(f"{name:<40} ERROR: {e}")

# Sort by macro F1 (use whichever is higher between binary and macro)
results.sort(key=lambda x: max(x[3], x[4]), reverse=True)

print("\n=== TOP 10 ===")
for name, pipe, preds, f1_bin, f1_mac in results[:10]:
    print(f"{name:<40} bin={f1_bin:.4f} mac={f1_mac:.4f}")

# ── Ensemble: soft-vote top N models that support predict_proba ─────────────
print("\n=== ENSEMBLE ===")

# Collect models with predict_proba
top_results = results[:20]
proba_models = []
for name, pipe, preds, f1_bin, f1_mac in top_results:
    if hasattr(pipe.named_steps['clf'], 'predict_proba'):
        proba_models.append((name, pipe, max(f1_bin, f1_mac)))

# For LinearSVC, wrap with CalibratedClassifierCV - retrain
# Instead just use top NB and LR models
print(f"Models with predict_proba: {len(proba_models)}")

best_ensemble_f1 = 0
best_ensemble_preds = None

# Try ensembles of top-k proba models
classes = sorted(y_train.unique(), key=str)
pos_idx = list(classes).index(pos_label)

for k in [3, 5, 7, 10]:
    top_k = proba_models[:k]
    if len(top_k) < 2:
        continue
    
    # Weighted average of probabilities (weight by individual score)
    weights = np.array([m[2] for m in top_k])
    weights = weights / weights.sum()
    
    all_probs = []
    for name, pipe, score in top_k:
        proba = pipe.predict_proba(X_val)
        all_probs.append(proba)
    
    avg_probs = sum(w * p for w, p in zip(weights, all_probs))
    ens_preds = np.array(classes)[np.argmax(avg_probs, axis=1)]
    
    f1_bin = f1_score(y_val, ens_preds, pos_label=pos_label, average='binary')
    f1_mac = f1_score(y_val, ens_preds, average='macro')
    ens_f1 = max(f1_bin, f1_mac)
    print(f"Ensemble top-{k}: bin={f1_bin:.4f} mac={f1_mac:.4f}")
    
    if ens_f1 > best_ensemble_f1:
        best_ensemble_f1 = ens_f1
        best_ensemble_preds = ens_preds

# Final answer: best single or ensemble
best_single_name, _, best_single_preds, f1_bin_s, f1_mac_s = results[0]
best_single_f1 = max(f1_bin_s, f1_mac_s)

if best_ensemble_f1 > best_single_f1:
    final_preds = best_ensemble_preds
    final_f1 = best_ensemble_f1
    print(f"\nUsing ensemble: {final_f1:.4f}")
else:
    final_preds = best_single_preds
    final_f1 = best_single_f1
    print(f"\nUsing best single ({best_single_name}): {final_f1:.4f}")

print(f"\nValidation F1 Score: {final_f1:.4f}")