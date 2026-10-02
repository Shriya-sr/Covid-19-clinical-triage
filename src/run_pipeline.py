import os
import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import load_and_clean_data, get_task_data
from modeling import train_models
from evaluation import evaluate_models, extract_feature_importance

def write_size_report(output_dir, size, tasks_metrics, df_shape):
    """Generates a highly structured, well-formatted markdown report for a specific subset size."""
    report_path = os.path.join(output_dir, 'size_report.md')
    with open(report_path, 'w') as f:
        f.write(f"# 📊 Dataset Size Report: {size:,}\n\n")
        f.write(f"> **Original Dataset Shape:** {df_shape[0]:,} rows, {df_shape[1]} columns\n\n")
        
        f.write("## 🛠️ Execution Strategies\n\n")
        f.write("| Strategy | Description |\n")
        f.write("|----------|-------------|\n")
        f.write("| **Data Sampling** | Stratified sampling ensures classes remain perfectly balanced proportional to the full dataset. |\n")
        f.write("| **Data Split** | `70%` Training, `15%` Validation, `15%` Testing. |\n")
        f.write("| **Imbalance Management** | **SMOTE** (Synthetic Minority Over-sampling Technique) synthesizes records for severe minority outcomes during training. |\n")
        f.write("| **Threshold Optimization** | Probability thresholds tuned on the Validation Set to maximize the **F0.5 Score**, aggressively prioritizing Precision/Accuracy. |\n\n")
        
        f.write("## 📈 Evaluation Results\n\n")
        
        for task, metrics_df in tasks_metrics.items():
            f.write(f"### Target Task: `{task.upper()}`\n\n")
            
            # Format the dataframe nicely for the markdown table
            df_fmt = metrics_df.copy()
            df_fmt['Accuracy'] = (df_fmt['Accuracy'] * 100).map('{:.2f}%'.format)
            df_fmt['Precision'] = (df_fmt['Precision'] * 100).map('{:.2f}%'.format)
            df_fmt['Recall'] = (df_fmt['Recall'] * 100).map('{:.2f}%'.format)
            df_fmt['F1'] = df_fmt['F1'].map('{:.3f}'.format)
            df_fmt['ROC-AUC'] = df_fmt['ROC-AUC'].map('{:.3f}'.format)
            df_fmt['PR-AUC'] = df_fmt['PR-AUC'].map('{:.3f}'.format)
            
            f.write(df_fmt[['Model', 'Threshold', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']].to_markdown(index=False))
            f.write("\n\n")
            
            # Write Conclusions based on the best model
            best_model_row = metrics_df.loc[metrics_df['Accuracy'].idxmax()]
            best_name = best_model_row['Model']
            best_acc = best_model_row['Accuracy'] * 100
            best_prec = best_model_row['Precision'] * 100
            
            f.write(f"#### 💡 Conclusion for {task.upper()}\n")
            f.write(f"The best performing model in terms of overall accuracy was **{best_name}**, achieving an accuracy of **{best_acc:.2f}%** and a precision of **{best_prec:.2f}%**. ")
            f.write(f"The probability threshold was heavily adjusted (T={best_model_row['Threshold']:.2f}) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.\n\n")
            f.write("---\n\n")
            
def write_run_summary(run_dir, sizes, run_id, all_metrics, df_shape):
    """Generates a parent summary markdown file for the entire run."""
    summary_path = os.path.join(run_dir, f'run_summary.md')
    with open(summary_path, 'w') as f:
        f.write(f"# 🚀 Run Summary: `{run_id}`\n\n")
        
        f.write("## 📋 Overview\n")
        f.write(f"This batch executed the COVID-19 Triage Machine Learning pipeline sequentially across **{len(sizes)} distinct dataset scales** ({', '.join([str(s) for s in sizes])}). ")
        f.write("The primary goal of this iteration was to resolve the 'Accuracy Paradox' by tuning probability thresholds for Precision/Accuracy (F0.5) instead of simple Recall (F1).\n\n")
        
        f.write("## 🏗️ Architecture Details\n\n")
        f.write("| Component | Configuration |\n")
        f.write("|-----------|---------------|\n")
        f.write("| **Splits** | Stratified `70%` Train, `15%` Validation, `15%` Test |\n")
        f.write("| **Resampling** | `imblearn.SMOTE` on the Training set |\n")
        f.write("| **Optimization** | Validation-set thresholding maximizing **F0.5** score |\n\n")
        
        f.write("---\n\n")
        f.write("# 📊 Detailed Run Results by Size\n\n")
        
        for size in sizes:
            f.write(f"## 🔹 Dataset Size: {size:,}\n\n")
            if size not in all_metrics:
                f.write("*No metrics available for this size.*\n\n")
                continue
                
            tasks_metrics = all_metrics[size]
            for task, metrics_df in tasks_metrics.items():
                f.write(f"### Target Task: `{task.upper()}`\n\n")
                
                df_fmt = metrics_df.copy()
                df_fmt['Accuracy'] = (df_fmt['Accuracy'] * 100).map('{:.2f}%'.format)
                df_fmt['Precision'] = (df_fmt['Precision'] * 100).map('{:.2f}%'.format)
                df_fmt['Recall'] = (df_fmt['Recall'] * 100).map('{:.2f}%'.format)
                df_fmt['F1'] = df_fmt['F1'].map('{:.3f}'.format)
                df_fmt['ROC-AUC'] = df_fmt['ROC-AUC'].map('{:.3f}'.format)
                df_fmt['PR-AUC'] = df_fmt['PR-AUC'].map('{:.3f}'.format)
                
                f.write(df_fmt[['Model', 'Threshold', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']].to_markdown(index=False))
                f.write("\n\n")
                
                best_model_row = metrics_df.loc[metrics_df['Accuracy'].idxmax()]
                best_name = best_model_row['Model']
                best_acc = best_model_row['Accuracy'] * 100
                best_prec = best_model_row['Precision'] * 100
                
                f.write(f"#### 💡 Conclusion for {task.upper()} (Size: {size:,})\n")
                f.write(f"The best performing model in terms of overall accuracy was **{best_name}**, achieving an accuracy of **{best_acc:.2f}%** and a precision of **{best_prec:.2f}%**. ")
                f.write(f"The probability threshold was heavily adjusted (T={best_model_row['Threshold']:.2f}) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.\n\n")
            f.write("---\n\n")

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
    
    all_metrics = {}
    
    for size in sizes:
        print(f"\\n{'='*50}\\nSTARTING SUBSET SIZE: {size}\\n{'='*50}")
        size_dir = os.path.join(run_dir, f"size_{size}")
        os.makedirs(size_dir, exist_ok=True)
        
        tasks_metrics = {}
        for task in tasks:
            metrics_df = run_task(df, task, size, size_dir)
            tasks_metrics[task] = metrics_df
            
        write_size_report(size_dir, size, tasks_metrics, df.shape)
        all_metrics[size] = tasks_metrics
        print(f"Subset {size} complete. Outputs saved in {size_dir}")
        
    write_run_summary(run_dir, sizes, run_id, all_metrics, df.shape)
    print(f"\\n{run_id.upper()} FULLY COMPLETE. Summary generated at {run_dir}/run_summary.md")
