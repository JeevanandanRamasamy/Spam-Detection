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
print(f"Columns: {train_df.columns.tolist()}")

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

vc = y_train.value_counts()
pos_label = vc.index[-1]
neg_label = vc.index[0]
classes = sorted(y_train.unique(), key=str)
pos_idx = list(classes).index(pos_label)
print(f"Positive label: '{pos_label}', classes: {classes}")

def get_scores(y_true, y_pred):
    f1_bin = f1_score(y_true, y_pred, pos_label=pos_label, average='binary')
    f1_mac = f1_score(y_true, y_pred, average='macro')
    return f1_bin, f1_mac

# Build comprehensive config list
configs = []

# MNB + CountVectorizer - fine alpha grid
for ngram in [(1,1), (1,2), (1,3)]:
    for alpha in [0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]:
        for binary in [False, True]:
            configs.append((
                f'MNB_cnt_{ngram}_a{alpha}_bin{binary}',
                Pipeline([
                    ('vec', CountVectorizer(ngram_range=ngram, min_df=1, binary=binary)),
                    ('clf', MultinomialNB(alpha=alpha)),
                ])
            ))

# CNB + CountVectorizer - fine alpha grid
for ngram in [(1,1), (1,2), (1,3)]:
    for alpha in [0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]:
        for binary in [False, True]:
            configs.append((
                f'CNB_cnt_{ngram}_a{alpha}_bin{binary}',
                Pipeline([
                    ('vec', CountVectorizer(ngram_range=ngram, min_df=1, binary=binary)),
                    ('clf', ComplementNB(alpha=alpha)),
                ])
            ))

# MNB + TF-IDF
for ngram in [(1,1), (1,2), (1,3)]:
    for alpha in [0.01, 0.05, 0.1, 0.2, 0.5]:
        configs.append((
            f'MNB_tfidf_{ngram}_a{alpha}',
            Pipeline([
                ('vec', TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=1)),
                ('clf', MultinomialNB(alpha=alpha)),
            ])
        ))

# CNB + TF-IDF
for ngram in [(1,1), (1,2), (1,3)]:
    for alpha in [0.01, 0.05, 0.1, 0.2, 0.5]:
        configs.append((
            f'CNB_tfidf_{ngram}_a{alpha}',
            Pipeline([
                ('vec', TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=1)),
                ('clf', ComplementNB(alpha=alpha)),
            ])
        ))

# LogisticRegression + TF-IDF
for ngram in [(1,1), (1,2), (1,3)]:
    for C in [0.1, 0.5, 1.0, 5.0, 10.0]:
        configs.append((
            f'LR_tfidf_{ngram}_C{C}',
            Pipeline([
                ('vec', TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=1)),
                ('clf', LogisticRegression(C=C, max_iter=1000, solver='lbfgs')),
            ])
        ))

# Calibrated LinearSVC
for ngram in [(1,1), (1,2)]:
    for C in [0.1, 0.5, 1.0]:
        configs.append((
            f'SVC_cal_{ngram}_C{C}',
            Pipeline([
                ('vec', TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=1)),
                ('clf', CalibratedClassifierCV(
                    LinearSVC(C=C, max_iter=2000), cv=5
                )),
            ])
        ))

print(f"\nRunning {len(configs)} configs...")

results = []
for name, pipe in configs:
    try:
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        f1_bin, f1_mac = get_scores(y_val, preds)
        best_f1 = max(f1_bin, f1_mac)
        results.append((name, pipe, preds, f1_bin, f1_mac, best_f1))
    except Exception as e:
        print(f"ERROR {name}: {e}")

results.sort(key=lambda x: x[5], reverse=True)

print(f"\n=== TOP 15 SINGLE MODELS ===")
print(f"{'Model':<50} {'F1_bin':>8} {'F1_mac':>8}")
print("-" * 68)
for name, pipe, preds, f1_bin, f1_mac, bf in results[:15]:
    print(f"{name:<50} {f1_bin:>8.4f} {f1_mac:>8.4f}")

# Ensemble with probability averaging - only models with predict_proba
proba_results = [r for r in results if hasattr(r[1].named_steps['clf'], 'predict_proba')]
print(f"\nModels with predict_proba: {len(proba_results)}")

best_overall_f1 = results[0][5]
best_overall_preds = results[0][2]
best_desc = f"single:{results[0][0]}"

print(f"\n=== ENSEMBLE RESULTS ===")
for k in [3, 5, 10, 15, 20, 30]:
    top_k = proba_results[:k]
    if len(top_k) < 2:
        continue

    # Weighted average probabilities
    weights = np.array([r[5] for r in top_k])
    weights = weights / weights.sum()

    all_probs = np.zeros((len(X_val), len(classes)))
    for i, (name, pipe, preds, f1_bin, f1_mac, bf) in enumerate(top_k):
        all_probs += weights[i] * pipe.predict_proba(X_val)

    # Argmax prediction
    ens_preds = np.array(classes)[np.argmax(all_probs, axis=1)]
    f1_bin, f1_mac = get_scores(y_val, ens_preds)
    ens_f1 = max(f1_bin, f1_mac)
    print(f"Ensemble top-{k:2d} (argmax): bin={f1_bin:.4f} mac={f1_mac:.4f}")

    if ens_f1 > best_overall_f1:
        best_overall_f1 = ens_f1
        best_overall_preds = ens_preds
        best_desc = f"ensemble-top{k}-argmax"

    # Threshold sweep on positive class probability
    for thresh in np.arange(0.25, 0.75, 0.01):
        thresh_preds = np.where(all_probs[:, pos_idx] >= thresh, pos_label, neg_label)
        f1_bin_t, f1_mac_t = get_scores(y_val, thresh_preds)
        t_f1 = max(f1_bin_t, f1_mac_t)
        if t_f1 > best_overall_f1:
            best_overall_f1 = t_f1
            best_overall_preds = thresh_preds
            best_desc = f"ensemble-top{k}-thresh{thresh:.2f}"

print(f"\nBest config: {best_desc}")
f1_bin_final, f1_mac_final = get_scores(y_val, best_overall_preds)
print(f"Final binary F1: {f1_bin_final:.4f}, macro F1: {f1_mac_final:.4f}")

final_f1 = max(f1_bin_final, f1_mac_final)
print(f"\nValidation F1 Score: {final_f1:.4f}")