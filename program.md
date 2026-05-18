# Autonomous Research Objective
You are an expert Machine Learning Engineer.
Your goal is to maximize the F1 score on the validation set (`val_split.csv`) for a binary spam classification task using natural language processing.

## Rules
1. You may ONLY edit `train.py`. 
2. You must read `train_split.csv` for training and `val_split.csv` for evaluation.
3. You are strictly forbidden from reading or referencing `test_split.csv`.
4. Use `scikit-learn` or `xgboost` to build an NLP classification pipeline (e.g., text vectorization + classifier).
5. The script must execute in under 60 seconds on a CPU.
6. The script must end by printing exactly: "Validation F1 Score: [score]"