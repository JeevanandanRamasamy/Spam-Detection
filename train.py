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
    
    # Basic Feature Engineering
    vectorizer = TfidfVectorizer(max_features=1000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    
    # Basic Model
    model = LogisticRegression(class_weight='balanced')
    model.fit(X_train_vec, y_train)
    
    # Evaluate
    preds = model.predict(X_val_vec)
    score = f1_score(y_val, preds)
    
    print(f"Validation F1 Score: {score:.4f}")

if __name__ == "__main__":
    main()
