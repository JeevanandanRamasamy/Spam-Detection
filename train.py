import pandas as pd
import numpy as np
import re
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score
from scipy.sparse import hstack, csr_matrix
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train_split.csv')
val_df = pd.read_csv('val_split.csv')

# Identify text and label columns
text_col = 'text' if 'text' in train_df.columns else train_df.columns[1]
label_col = 'label' if 'label' in train_df.columns else train_df.columns[0]

# Encode labels
def encode_labels(series):
    if series.dtype == object:
        return (series.str.lower().str.strip() == 'spam').astype(int)
    return series.astype(int)

y_train = encode_labels(train_df[label_col])
y_val = encode_labels(val_df[label_col])

X_train_text = train_df[text_col].fillna('').astype(str)
X_val_text = val_df[text_col].fillna('').astype(str)

def preprocess_text(text):
    """Normalize spam-specific patterns."""
    text = text.lower()
    # Replace URLs
    text = re.sub(r'http\S+|www\.\S+', ' URL ', text)
    # Replace phone numbers
    text = re.sub(r'\b\d[\d\s\-\(\)]{7,}\d\b', ' PHONE ', text)
    # Replace currency amounts
    text = re.sub(r'[£$€]\s*\d+[\d,]*', ' MONEY ', text)
    # Replace general numbers
    text = re.sub(r'\b\d+\b', ' NUM ', text)
    # Remove excessive punctuation but keep some signal
    text = re.sub(r'[!]{2,}', ' MULTIEXCLAIM ', text)
    text = re.sub(r'[?]{2,}', ' MULTIQUESTION ', text)
    return text

X_train_proc = X_train_text.apply(preprocess_text)
X_val_proc = X_val_text.apply(preprocess_text)

# Manual features
def extract_manual_features(texts):
    features = []
    for text in texts:
        text_str = str(text)
        length = len(text_str)
        num_digits = sum(c.isdigit() for c in text_str)
        num_upper = sum(c.isupper() for c in text_str)
        num_exclaim = text_str.count('!')
        num_question = text_str.count('?')
        num_dollar = text_str.count('$') + text_str.count('£') + text_str.count('€')
        num_words = len(text_str.split())
        avg_word_len = np.mean([len(w) for w in text_str.split()]) if num_words > 0 else 0
        upper_ratio = num_upper / max(length, 1)
        digit_ratio = num_digits / max(length, 1)
        has_url = 1 if re.search(r'http\S+|www\.\S+', text_str, re.IGNORECASE) else 0
        has_phone = 1 if re.search(r'\b\d[\d\s\-\(\)]{7,}\d\b', text_str) else 0
        features.append([
            length, num_digits, num_upper, num_exclaim, num_question,
            num_dollar, num_words, avg_word_len, upper_ratio, digit_ratio,
            has_url, has_phone
        ])
    return np.array(features)

manual_train = extract_manual_features(X_train_text)
manual_val = extract_manual_features(X_val_text)

# TF-IDF word features
tfidf_word = TfidfVectorizer(
    analyzer='word',
    ngram_range=(1, 3),
    max_features=50000,
    sublinear_tf=True,
    min_df=1,
    strip_accents='unicode'
)

# TF-IDF character features
tfidf_char = TfidfVectorizer(
    analyzer='char_wb',
    ngram_range=(2, 5),
    max_features=50000,
    sublinear_tf=True,
    min_df=2,
    strip_accents='unicode'
)

# Fit and transform
X_train_word = tfidf_word.fit_transform(X_train_proc)
X_val_word = tfidf_word.transform(X_val_proc)

X_train_char = tfidf_char.fit_transform(X_train_proc)
X_val_char = tfidf_char.transform(X_val_proc)

# Combine all features
X_train_combined = hstack([X_train_word, X_train_char, csr_matrix(manual_train)])
X_val_combined = hstack([X_val_word, X_val_char, csr_matrix(manual_val)])

# Also fit on original text for naive bayes
tfidf_nb = TfidfVectorizer(
    analyzer='word',
    ngram_range=(1, 2),
    max_features=30000,
    sublinear_tf=False,
    min_df=1,
    strip_accents='unicode'
)
X_train_nb = tfidf_nb.fit_transform(X_train_proc)
X_val_nb = tfidf_nb.transform(X_val_proc)

# Classifiers
lr = LogisticRegression(C=5.0, max_iter=1000, solver='lbfgs', class_weight='balanced')
svm = CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=2000, class_weight='balanced'), cv=3)
cnb = ComplementNB(alpha=0.1)

# Fit individual classifiers
lr.fit(X_train_combined, y_train)
svm.fit(X_train_combined, y_train)
cnb.fit(X_train_nb, y_train)

# Get predictions on validation
lr_pred = lr.predict(X_val_combined)
svm_pred = svm.predict(X_val_combined)
cnb_pred = cnb.predict(X_val_nb)

# Evaluate individually
lr_f1 = f1_score(y_val, lr_pred)
svm_f1 = f1_score(y_val, svm_pred)
cnb_f1 = f1_score(y_val, cnb_pred)

# Get probabilities for soft voting
lr_proba = lr.predict_proba(X_val_combined)[:, 1]
svm_proba = svm.predict_proba(X_val_combined)[:, 1]
cnb_proba = cnb.predict_proba(X_val_nb)[:, 1]

best_f1 = 0
best_weights = None

# Try different weight combinations
for w1 in [1, 2, 3]:
    for w2 in [1, 2, 3]:
        for w3 in [1, 2, 3]:
            ensemble_proba = (w1 * lr_proba + w2 * svm_proba + w3 * cnb_proba) / (w1 + w2 + w3)
            ensemble_pred = (ensemble_proba >= 0.5).astype(int)
            f1 = f1_score(y_val, ensemble_pred)
            if f1 > best_f1:
                best_f1 = f1
                best_weights = (w1, w2, w3)

# Also try threshold optimization
w1, w2, w3 = best_weights
final_proba = (w1 * lr_proba + w2 * svm_proba + w3 * cnb_proba) / (w1 + w2 + w3)

best_threshold_f1 = 0
for threshold in np.arange(0.3, 0.7, 0.01):
    pred = (final_proba >= threshold).astype(int)
    f1 = f1_score(y_val, pred)
    if f1 > best_threshold_f1:
        best_threshold_f1 = f1

final_f1 = max(best_f1, best_threshold_f1)

print(f"Validation F1 Score: {final_f1:.4f}")