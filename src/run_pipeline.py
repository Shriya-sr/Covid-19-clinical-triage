import os
import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import load_and_clean_data, get_task_data
from modeling import train_models
from evaluation import evaluate_models, extract_feature_importance

def write_size_report(output_dir, size, tasks_metrics, df_shape):
    """Generates a detailed, well-formatted markdown report for a specific subset size."""
    report_path = os.path.join(output_dir, 'size_report.md')
    with open(report_path, 'w') as f:
        f.write(f"# Dataset Size Report: {size}\\n\\n")
        f.write(f"> **Date Executed:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n")
        f.write(f"> **Original Dataset Shape:** {df_shape}\\n\\n")
        
        f.write("## Execution Strategies\\n")
        f.write("- **Data Sampling**: Stratified sampling was applied to precisely limit the input dataset to the target subset size, ensuring classes remained balanced.\\n")
        f.write("- **Data Split (70/15/15)**: The subset was split into 70% Training, 15% Validation, and 15% Testing segments.\\n")
        f.write("- **Imbalance Management (SMOTE)**: Synthetic Minority Over-sampling Technique (SMOTE) was injected into the training pipeline to synthesize records for minority classes (severe outcomes), creating robust decision boundaries.\\n")
        f.write("- **Threshold Optimization (F0.5 Score)**: To combat the 'Accuracy Paradox', the probability decision threshold was dynamically tuned on the Validation Set to maximize the **F0.5 Score** (weighing Precision higher than Recall). This drastically reduces False Positives.\\n\\n")
        
        f.write("## 📊 Evaluation Results\\n\\n")
        for task, metrics_df in tasks_metrics.items():
            f.write(f"### Target Task: `{task.upper()}`\\n")
            f.write(metrics_df[['Model', 'Threshold', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC']].to_markdown(index=False))
            f.write("\\n\\n")
            
def write_run_summary(run_dir, sizes, run_id):
    """Generates a parent summary markdown file for the entire run."""
    summary_path = os.path.join(run_dir, f'run_summary.md')
    with open(summary_path, 'w') as f:
        f.write(f"# Run Summary: {run_id}\\n\\n")
        f.write(f"**Execution Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n\\n")
        f.write("## Overview\\n")
        f.write(f"This run executed the full COVID-19 Triage Machine Learning pipeline across {len(sizes)} distinct dataset scales: ")
        f.write(", ".join([str(s) for s in sizes]) + ".\\n\\n")
        
        f.write("## Architecture Details\\n")
        f.write("- **Splitting Strategy**: Stratified 70% Train, 15% Validation, 15% Test.\\n")
        f.write("- **Imbalance Strategy**: Imblearn SMOTE on the Training set.\\n")
        f.write("- **Metric Optimization**: Validation-set probability thresholding tuned for maximum **F0.5** score to prioritize Accuracy and Precision.\\n\\n")
        
        f.write("## Directory Structure\\n")
        f.write("Explore the directories below for exact metrics, Confusion Matrices, ROC curves, and Feature Importances for each scale:\\n")
        for size in sizes:
            f.write(f"- 📁 `size_{size}/`\\n")
            f.write(f"  - 📄 `size_report.md` (Detailed metrics for {size})\\n")
            f.write(f"  - 📁 `figures/` (Confusion Matrices, ROC/PR Curves)\\n")

def get_next_run_dir(base_dir="../results/runs"):
    """Finds the next available run_N directory."""
    os.makedirs(base_dir, exist_ok=True)
    existing_runs = [d for d in os.listdir(base_dir) if d.startswith('run_') and d.split('_')[1].isdigit()]
    if not existing_runs:
        return os.path.join(base_dir, 'run_1'), 'run_1'
    
    run_nums = [int(d.split('_')[1]) for d in existing_runs]
    next_num = max(run_nums) + 1
    return os.path.join(base_dir, f'run_{next_num}'), f'run_{next_num}'

def run_task(df, task_name, subset_size, output_dir):
    print(f"\\n--- Running Task: {task_name.upper()} (Size: {subset_size}) ---")
    
    X, y = get_task_data(df, task=task_name, subset_size=subset_size)
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    # 70/15/15 Split
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1764, random_state=42, stratify=y_train_val)
    
    fitted_pipelines = train_models(X_train, y_train)
    
    print("Evaluating models and optimizing thresholds...")
    metrics_df = evaluate_models(fitted_pipelines, X_val, y_val, X_test, y_test, task_name, output_dir)
    print(metrics_df[['Model', 'Threshold', 'Accuracy', 'Precision', 'Recall', 'F1']])
    
    if 'Random Forest' in fitted_pipelines:
        fi_df = extract_feature_importance(fitted_pipelines['Random Forest'], X_train.columns)
        if fi_df is not None:
            fi_df.to_csv(os.path.join(output_dir, f'{task_name}_feature_importance.csv'), index=False)
            
    return metrics_df

if __name__ == "__main__":
    df = load_and_clean_data("../data/Covid Data.csv")
    
    sizes = [50000, 100000, 500000, 1000000]
    tasks = ['icu', 'intubed', 'death']
    
    run_dir, run_id = get_next_run_dir()
    os.makedirs(run_dir, exist_ok=True)
    print(f"\\n{'='*50}\\nINITIALIZING {run_id.upper()}\\n{'='*50}")
    
    for size in sizes:
        print(f"\\n{'='*50}\\nSTARTING SUBSET SIZE: {size}\\n{'='*50}")
        size_dir = os.path.join(run_dir, f"size_{size}")
        os.makedirs(size_dir, exist_ok=True)
        
        tasks_metrics = {}
        for task in tasks:
            metrics_df = run_task(df, task, size, size_dir)
            tasks_metrics[task] = metrics_df
            
        write_size_report(size_dir, size, tasks_metrics, df.shape)
        print(f"Subset {size} complete. Outputs saved in {size_dir}")
        
    write_run_summary(run_dir, sizes, run_id)
    print(f"\\n{run_id.upper()} FULLY COMPLETE. Summary generated at {run_dir}/run_summary.md")
