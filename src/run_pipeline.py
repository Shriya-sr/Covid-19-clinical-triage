import os
import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import load_and_clean_data, get_task_data
from modeling import train_models
from evaluation import evaluate_models, extract_feature_importance

def write_run_report(output_dir, size, tasks_metrics, df_shape):
    """Generates a markdown report for the specific run."""
    report_path = os.path.join(output_dir, 'run_report.md')
    with open(report_path, 'w') as f:
        f.write(f"# Run Report - Subset Size: {size}\\n\\n")
        f.write(f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n")
        f.write(f"**Dataset Base Shape:** {df_shape}\\n\\n")
        
        f.write("## Strategies Used\\n")
        f.write("- **Data Scaling**: Stratified sampling was used to limit data size to target subset.\\n")
        f.write("- **70/15/15 Split**: Data split into 70% Train, 15% Validation, 15% Test.\\n")
        f.write("- **Imbalance Handling (SMOTE)**: Synthetic Minority Over-sampling Technique (SMOTE) applied to training data to address severe class imbalances.\\n")
        f.write("- **Threshold Tuning**: Decision threshold optimized on the 15% Validation set to maximize F1-score, significantly improving Precision and Accuracy over default thresholds.\\n\\n")
        
        f.write("## Results Summary\\n")
        for task, metrics_df in tasks_metrics.items():
            f.write(f"### Task: {task.upper()}\\n")
            f.write(metrics_df[['Model', 'Threshold', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']].to_markdown(index=False))
            f.write("\\n\\n")

def run_task(df, task_name, subset_size, output_dir):
    print(f"\\n--- Running Task: {task_name.upper()} (Size: {subset_size}) ---")
    
    # 1. Get subset data (stratified)
    X, y = get_task_data(df, task=task_name, subset_size=subset_size)
    print(f"Data shape: X={X.shape}, y={y.shape}")
    print("Target distribution:")
    print(y.value_counts(normalize=True))
    
    # 2. 70/15/15 Split
    # First split off 15% for test (leaving 85% for train+val)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    
    # Then split 15% for val from the original data size -> 15/85 = 0.1764 of train_val
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1764, random_state=42, stratify=y_train_val)
    
    # 3. Train models (SMOTE is handled inside)
    fitted_pipelines = train_models(X_train, y_train)
    
    # 4. Evaluate models (Threshold tuned on Val, evaluated on Test)
    print("Evaluating models and optimizing thresholds...")
    metrics_df = evaluate_models(fitted_pipelines, X_val, y_val, X_test, y_test, task_name, output_dir)
    print(metrics_df[['Model', 'Threshold', 'Accuracy', 'Precision', 'Recall', 'F1']])
    
    # 5. Feature importance
    if 'Random Forest' in fitted_pipelines:
        fi_df = extract_feature_importance(fitted_pipelines['Random Forest'], X_train.columns)
        if fi_df is not None:
            fi_df.to_csv(os.path.join(output_dir, f'{task_name}_feature_importance.csv'), index=False)
            
    return metrics_df

if __name__ == "__main__":
    df = load_and_clean_data("../data/Covid Data.csv")
    
    sizes = [50000, 100000, 500000, 1000000]
    tasks = ['icu', 'intubed', 'death']
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for size in sizes:
        print(f"\\n{'='*50}\\nSTARTING RUN FOR SUBSET SIZE: {size}\\n{'='*50}")
        output_dir = f"../results/runs/run_{timestamp}_size_{size}"
        os.makedirs(output_dir, exist_ok=True)
        
        tasks_metrics = {}
        for task in tasks:
            metrics_df = run_task(df, task, size, output_dir)
            tasks_metrics[task] = metrics_df
            
        write_run_report(output_dir, size, tasks_metrics, df.shape)
        print(f"Run {size} complete. Outputs saved in {output_dir}")
