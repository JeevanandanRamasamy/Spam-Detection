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
    main()import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

# Load the datasets
try:
    train_df = pd.read_csv('train_split.csv')
    val_df = pd.read_csv('val_split.csv')
except FileNotFoundError as e:
    print(f"Error: {e}. Make sure 'train_split.csv' and 'val_split.csv' are in the same directory.")
    exit()

# Define features (X) and target (y)
X_train = train_df['text']
y_train = train_df['label']
X_val = val_df['text']
y_val = val_df['label']

# Create a pipeline for text classification
# TfidfVectorizer converts text to numerical features
# MultinomialNB is a good baseline classifier for text data
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', MultinomialNB()),
])

# Train the model
pipeline.fit(X_train, y_train)

# Make predictions on the validation set
y_pred = pipeline.predict(X_val)

# Calculate the F1 score
f1 = f1_score(y_val, y_pred)

# Print the validation F1 score in the required format
print(f"Validation F1 Score: {f1}")
