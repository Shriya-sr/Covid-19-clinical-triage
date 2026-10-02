import os
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import load_and_clean_data, get_task_data
from modeling import train_models
from evaluation import evaluate_models, extract_feature_importance

def run_task(df, task_name):
    print(f"\n--- Running Task: {task_name.upper()} ---")
    X, y = get_task_data(df, task=task_name)
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    # Check class imbalance
    print("Target distribution:")
    print(y.value_counts(normalize=True))
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train models
    fitted_pipelines = train_models(X_train, y_train)
    
    # Evaluate
    print("Evaluating models...")
    metrics_df = evaluate_models(fitted_pipelines, X_test, y_test, task_name)
    print(metrics_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC']])
    
    # Feature importance
    print(f"\nExtracting Feature Importance for {task_name.upper()} (Random Forest)...")
    if 'Random Forest' in fitted_pipelines:
        fi_df = extract_feature_importance(fitted_pipelines['Random Forest'], X_train.columns)
        if fi_df is not None:
            fi_df.to_csv(f'../results/metrics/{task_name}_feature_importance.csv', index=False)
            print(fi_df.head(10))

if __name__ == "__main__":
    df = load_and_clean_data("../data/Covid Data.csv")
    
    for task in ['icu', 'intubed', 'death']:
        run_task(df, task)
