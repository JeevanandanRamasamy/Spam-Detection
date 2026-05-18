import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
from sklearn.metrics import f1_score

def main():
    # Load data
    train = pd.read_csv('train_split.csv')
    val = pd.read_csv('val_split.csv')
    
    X_train, y_train = train['text'], train['label']
    X_val, y_val = val['text'], val['label']
    
    # Feature Engineering with TF-IDF - enhanced parameters
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 3),
        stop_words='english',
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    
    # Train XGBoost model with tuned hyperparameters
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train_vec, y_train)
    
    # Evaluate on validation set
    preds = model.predict(X_val_vec)
    score = f1_score(y_val, preds)
    
    print(f"Validation F1 Score: {score:.4f}")

if __name__ == "__main__":
    main()
