import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from scipy.sparse import hstack

def main():
    # Load data
    train = pd.read_csv('train_split.csv')
    val = pd.read_csv('val_split.csv')
    
    X_train, y_train = train['text'], train['label']
    X_val, y_val = val['text'], val['label']
    
    # Feature Engineering with TF-IDF - word-level features
    word_vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 3),
        stop_words='english',
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    X_train_word = word_vectorizer.fit_transform(X_train)
    X_val_word = word_vectorizer.transform(X_val)
    
    # Feature Engineering with TF-IDF - character-level features
    char_vectorizer = TfidfVectorizer(
        max_features=5000,
        analyzer='char',
        ngram_range=(2, 5),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    X_train_char = char_vectorizer.fit_transform(X_train)
    X_val_char = char_vectorizer.transform(X_val)
    
    # Combine features
    X_train_vec = hstack([X_train_word, X_train_char])
    X_val_vec = hstack([X_val_word, X_val_char])
    
    # Train Random Forest model with tuned hyperparameters
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train_vec, y_train)
    
    # Evaluate on validation set
    preds = model.predict(X_val_vec)
    score = f1_score(y_val, preds)
    
    print(f"Validation F1 Score: {score:.4f}")

if __name__ == "__main__":
    main()
