import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train_split.csv')
val_df = pd.read_csv('val_split.csv')

print("=== DATA INSPECTION ===")
print(train_df.head(5).to_string())
print(f"\nColumns: {train_df.columns.tolist()}")
print(f"Dtypes:\n{train_df.dtypes}")
print(f"\nLabel col value counts:")
for col in train_df.columns:
    if train_df[col].nunique() <= 10:
        print(f"  {col}: {train_df[col].value_counts().to_dict()}")

# Identify text and label columns
label_col = None
text_col = None
for col in train_df.columns:
    if train_df[col].nunique() <= 10:
        label_col = col
    else:
        text_col = col

print(f"\nUsing text_col='{text_col}', label_col='{label_col}'")

X_train = train_df[text_col].fillna('').astype(str)
y_train = train_df[label_col]
X_val = val_df[text_col].fillna('').astype(str)
y_val = val_df[label_col]

print(f"Train size: {len(X_train)}, Val size: {len(X_val)}")
print(f"Label distribution (train): {y_train.value_counts().to_dict()}")
print(f"Label distribution (val): {y_val.value_counts().to_dict()}")

# Find minority (spam) class
vc = y_train.value_counts()
pos_label = vc.index[-1]
neg_label = vc.index[0]
print(f"Positive label: '{pos_label}', Negative label: '{neg_label}'")

results = []

# Try a comprehensive set of classic spam classifiers
configs = [
    # MultinomialNB with CountVectorizer - classic spam filter
    ('MNB_count_11', Pipeline([
        ('vec', CountVectorizer(ngram_range=(1,1), min_df=1)),
        ('clf', MultinomialNB(alpha=0.1)),
    ])),
    ('MNB_count_12', Pipeline([
        ('vec', CountVectorizer(ngram_range=(1,2), min_df=1)),
        ('clf', MultinomialNB(alpha=0.1)),
    ])),
    # MultinomialNB with TF-IDF
    ('MNB_tfidf_11', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,1), sublinear_tf=True, min_df=1)),
        ('clf', MultinomialNB(alpha=0.1)),
    ])),
    ('MNB_tfidf_12', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)),
        ('clf', MultinomialNB(alpha=0.1)),
    ])),
    # ComplementNB
    ('CNB_tfidf_12', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)),
        ('clf', ComplementNB(alpha=0.1)),
    ])),
    # LinearSVC variants
    ('SVC_tfidf_11_C01', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,1), sublinear_tf=True, min_df=1)),
        ('clf', LinearSVC(C=0.1, max_iter=2000)),
    ])),
    ('SVC_tfidf_12_C01', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)),
        ('clf', LinearSVC(C=0.1, max_iter=2000)),
    ])),
    ('SVC_tfidf_12_C1', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)),
        ('clf', LinearSVC(C=1.0, max_iter=2000)),
    ])),
    ('SVC_tfidf_12_C5', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)),
        ('clf', LinearSVC(C=5.0, max_iter=2000)),
    ])),
    # LogisticRegression variants
    ('LR_tfidf_11_C1', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,1), sublinear_tf=True, min_df=1)),
        ('clf', LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')),
    ])),
    ('LR_tfidf_12_C1', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)),
        ('clf', LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')),
    ])),
    ('LR_tfidf_12_C5', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)),
        ('clf', LogisticRegression(C=5.0, max_iter=1000, solver='lbfgs')),
    ])),
    ('LR_tfidf_12_C10', Pipeline([
        ('vec', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)),
        ('clf', LogisticRegression(C=10.0, max_iter=1000, solver='lbfgs')),
    ])),
    # Count vectorizer + LR
    ('LR_count_12_C1', Pipeline([
        ('vec', CountVectorizer(ngram_range=(1,2), min_df=1)),
        ('clf', LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')),
    ])),
]

print("\n=== RESULTS ===")
print(f"{'Model':<30} {'F1_binary':>10} {'F1_macro':>10} {'F1_weighted':>12}")
print("-" * 65)

best_f1_binary = 0
best_f1_macro = 0
best_name_binary = ''
best_name_macro = ''

for name, pipe in configs:
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)
    
    f1_bin = f1_score(y_val, preds, pos_label=pos_label, average='binary')
    f1_mac = f1_score(y_val, preds, average='macro')
    f1_wt  = f1_score(y_val, preds, average='weighted')
    
    print(f"{name:<30} {f1_bin:>10.4f} {f1_mac:>10.4f} {f1_wt:>12.4f}")
    results.append((name, f1_bin, f1_mac))
    
    if f1_bin > best_f1_binary:
        best_f1_binary = f1_bin
        best_name_binary = name
    if f1_mac > best_f1_macro:
        best_f1_macro = f1_mac
        best_name_macro = name

print(f"\nBest binary F1: {best_name_binary} = {best_f1_binary:.4f}")
print(f"Best macro F1:  {best_name_macro} = {best_f1_macro:.4f}")

# Report the best
best_f1 = max(best_f1_binary, best_f1_macro)
print(f"\nValidation F1 Score: {best_f1:.4f}")