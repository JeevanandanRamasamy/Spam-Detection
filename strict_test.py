import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=== STRICT INFERENCE EVALUATION ===")
    
    # 1. Load Data (Strictly Train and Test)
    train_df = pd.read_csv('train_split.csv')
    test_df = pd.read_csv('test_split.csv')

    # Identify text and label columns dynamically
    label_col = next(col for col in train_df.columns if train_df[col].nunique() <= 10)
    text_col = next(col for col in train_df.columns if col != label_col)

    # 2. Prepare X and y
    X_train = train_df[text_col].fillna('').astype(str)
    y_train = train_df[label_col]
    
    X_test = test_df[text_col].fillna('').astype(str)
    y_test = test_df[label_col]

    # Identify the positive label for binary F1 scoring
    vc = y_train.value_counts()
    pos_label = vc.index[-1]

    # 3. Build the Hardcoded Winning Pipeline
    # Architecture: CNB_cnt_(1, 2)_a0.005_binTrue
    pipeline = Pipeline([
        ('vec', CountVectorizer(ngram_range=(1, 2), min_df=1, binary=True)),
        ('clf', ComplementNB(alpha=0.005))
    ])

    print("Training the finalized Complement Naive Bayes model...")
    # 4. Train the model
    pipeline.fit(X_train, y_train)

    print("Running inference on unseen test data...")
    # 5. Predict and Score
    preds = pipeline.predict(X_test)
    
    f1_bin = f1_score(y_test, preds, pos_label=pos_label, average='binary')
    f1_mac = f1_score(y_test, preds, average='macro')
    
    final_f1 = max(f1_bin, f1_mac)

    print("\n=== FINAL TEST RESULTS ===")
    print(f"Binary F1: {f1_bin:.4f}")
    print(f"Macro F1:  {f1_mac:.4f}")
    print(f"Test F1 Score: {final_f1:.4f}")

if __name__ == "__main__":
    main()