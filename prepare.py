import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_data():
    # Load the Kaggle SMS Spam dataset
    df = pd.read_csv('spam.csv', encoding='latin-1')
    
    # Convert labels to binary (spam = 1, ham = 0)
    df.columns = ['label', 'text']
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    
    # Step 1: Split off 80% for Training
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    # Step 2: Split the remaining 20% into Validation (10%) and Test (10%)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['label'])
    
    # Save the splits
    train_df.to_csv('train_split.csv', index=False)
    val_df.to_csv('val_split.csv', index=False)
    test_df.to_csv('test_split.csv', index=False)
    
    print(f"Data prepared!")
    print(f"Training rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")

if __name__ == "__main__":
    prepare_data()