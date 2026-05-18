import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

def main():
    # Load data
    train = pd.read_csv('train_split.csv')
    val = pd.read_csv('val_split.csv')
    
    X_train, y_train = train['text'], train['label']
    X_val, y_val = val['text'], val['label']
    
    # Feature Engineering with TF-IDF - optimized parameters
    vectorizer = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        stop_words='english',
        min_df=1,
        max_df=0.9,
        sublinear_tf=True,
        norm='l2'
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    
    # Train Logistic Regression model with tuned hyperparameters
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver='saga',
        penalty='l2',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_vec, y_train)
    
    # Evaluate on validation set
    preds = model.predict(X_val_vec)
    score = f1_score(y_val, preds)
    
    print(f"Validation F1 Score: {score:.4f}")

if __name__ == "__main__":
    main()
