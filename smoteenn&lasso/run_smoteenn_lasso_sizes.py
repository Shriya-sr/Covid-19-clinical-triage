import os
import sys
import time
import pandas as pd
import numpy as np

# Add parent directory to path to import existing modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from preprocessing import load_and_clean_data, get_task_data, create_preprocessing_pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.combine import SMOTEENN
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, fbeta_score, 
                             roc_auc_score, average_precision_score)

def get_models():
    """Models matching run_2 exactly."""
    return {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1),
        'XGBoost': XGBClassifier(random_state=42, n_estimators=100, use_label_encoder=False, eval_metric='logloss', n_jobs=-1)
    }

def optimize_threshold(y_true, y_prob):
    """Finds the threshold that maximizes F0.5 score (prioritizing precision)."""
    best_threshold = 0.5
    best_f05 = 0
    thresholds = np.linspace(0.1, 0.9, 81)
    
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f05 = fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)
        if f05 > best_f05:
            best_f05 = f05
            best_threshold = t
            
    return best_threshold

def evaluate_predictions(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'Threshold': round(threshold, 3),
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'F0.5': fbeta_score(y_true, y_pred, beta=0.5, zero_division=0),
        'ROC-AUC': roc_auc_score(y_true, y_prob),
        'PR-AUC': average_precision_score(y_true, y_prob)
    }

def run_smoteenn_lasso_sizes():
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/Covid Data.csv'))
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../results/runs/smoteenn_lasso'))
    
    print(f"Loading data from {data_path}...")
    df = load_and_clean_data(data_path)
    
    sizes = [50000, 100000, 500000]
    tasks = ['icu', 'intubed', 'death']
    
    actual_sizes_log = []
    
    for size in sizes:
        print(f"\n{'='*50}\nSTARTING SUBSET SIZE: {size}\n{'='*50}")
        size_dir = os.path.join(results_dir, f"size_{size}")
        os.makedirs(size_dir, exist_ok=True)
        
        for task in tasks:
            t0 = time.time()
            print(f"\n--- Running Task: {task.upper()} (Target Size: {size}) ---")
            
            X, y = get_task_data(df, task=task, subset_size=size)
            actual_size = len(X)
            print(f"Data shape after cleaning/filtering: X={X.shape}, y={y.shape}. Actual Size Used: {actual_size}")
            
            actual_sizes_log.append({
                'Requested_Size': size,
                'Task': task,
                'Actual_Rows_Used': actual_size
            })
            
            # Exact split matching run_pipeline.py: 70/15/15
            X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
            X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1764, random_state=42, stratify=y_train_val)
            
            print(f"Splits - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
            
            preprocessor = create_preprocessing_pipeline(X_train)
            from imblearn.under_sampling import EditedNearestNeighbours
            from imblearn.over_sampling import SMOTE
            enn = EditedNearestNeighbours(n_jobs=-1)
            smote = SMOTE(random_state=42)
            smoteenn = SMOTEENN(smote=smote, enn=enn, random_state=42)
            lasso = SelectFromModel(LogisticRegression(penalty='l1', solver='saga', C=1.0, random_state=42, max_iter=5000, n_jobs=-1))
            
            models = get_models()
            metrics_results = []
            
            for model_name, model in models.items():
                print(f"Training {model_name}...")
                mt0 = time.time()
                
                pipeline = ImbPipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('smoteenn', smoteenn),
                    ('lasso', lasso),
                    ('classifier', model)
                ])
                
                # Fit the pipeline
                pipeline.fit(X_train, y_train)
                
                # Extract diagnostics
                # To get shapes and lasso feature count, we can access the steps
                try:
                    # Actually, ImbPipeline doesn't expose fit_resample outputs easily without a hack.
                    # We can refit SMOTEENN + Preprocessor just to get sizes if needed, or get it from the pipeline.
                    # A reliable way is to just do a pass for the sizes on the first model, then reuse.
                    pass
                except:
                    pass
                
                # Let's get the SMOTEENN and LASSO stats manually for the report
                if model_name == 'Logistic Regression': # Do it once
                    X_train_prep = preprocessor.fit_transform(X_train)
                    X_res, y_res = smoteenn.fit_resample(X_train_prep, y_train)
                    train_size_before = len(X_train_prep)
                    train_size_after = len(X_res)
                    lasso.fit(X_res, y_res)
                    n_lasso_features = lasso.get_support().sum()
                
                mt1 = time.time()
                print(f"  -> Trained in {mt1 - mt0:.2f} seconds.")
                
                # Predict validation and test
                if hasattr(pipeline.named_steps['classifier'], "predict_proba"):
                    y_val_prob = pipeline.predict_proba(X_val)[:, 1]
                    y_test_prob = pipeline.predict_proba(X_test)[:, 1]
                else:
                    y_val_prob = pipeline.decision_function(X_val)
                    y_test_prob = pipeline.decision_function(X_test)
                
                # Thresholds
                # a) Default 0.5
                default_metrics = evaluate_predictions(y_test, y_test_prob, 0.5)
                default_metrics.update({
                    'Model': model_name,
                    'Tuning': 'Default 0.5',
                    'Train_Before_SMOTEENN': train_size_before,
                    'Train_After_SMOTEENN': train_size_after,
                    'LASSO_Features': n_lasso_features
                })
                metrics_results.append(default_metrics)
                
                # b) Tuned F0.5
                opt_threshold = optimize_threshold(y_val, y_val_prob)
                tuned_metrics = evaluate_predictions(y_test, y_test_prob, opt_threshold)
                tuned_metrics.update({
                    'Model': model_name,
                    'Tuning': 'Tuned F0.5',
                    'Train_Before_SMOTEENN': train_size_before,
                    'Train_After_SMOTEENN': train_size_after,
                    'LASSO_Features': n_lasso_features
                })
                metrics_results.append(tuned_metrics)
            
            # Save task metrics
            results_df = pd.DataFrame(metrics_results)
            cols = ['Model', 'Tuning', 'Threshold', 'Accuracy', 'Precision', 'Recall', 'F1', 'F0.5', 'ROC-AUC', 'PR-AUC', 'Train_Before_SMOTEENN', 'Train_After_SMOTEENN', 'LASSO_Features']
            results_df = results_df[cols]
            
            csv_path = os.path.join(size_dir, f"{task}_smoteenn_lasso_metrics.csv")
            results_df.to_csv(csv_path, index=False)
            t1 = time.time()
            print(f"Saved {task} metrics to {csv_path}. Task completed in {t1 - t0:.2f} seconds.")
            
    # Save the actual sizes log
    pd.DataFrame(actual_sizes_log).to_csv(os.path.join(results_dir, 'actual_sizes_log.csv'), index=False)
    
    # Generate Report
    print("\nGenerating smoteennresults.md...")
    report_path = os.path.join(results_dir, '../smoteennresults.md')
    with open(report_path, 'w') as f:
        f.write("# 🚀 Run Summary: SMOTEENN + LASSO\n\n")
        f.write("## 📋 Overview\n")
        f.write("This batch executed the SMOTEENN + LASSO pipeline sequentially across 3 distinct dataset sizes (50k, 100k, 500k). ")
        f.write("Size 1,000,000 was deliberately excluded because ENN's $O(N^2)$ scaling makes it computationally prohibitive for this dataset. ")
        f.write("Additionally, the `ICU` and `INTUBED` targets are capped at exactly 200,031 available rows (the total number of hospitalized patients), meaning sizes beyond 500k would yield identical data for those tasks anyway.\n\n")
        f.write("It evaluates both the default (0.5) threshold and F0.5-tuned threshold, alongside feature reduction tracking.\n\n")
        
        f.write("## 🏗️ Architecture Details\n\n")
        f.write("| Component | Configuration |\n")
        f.write("|-----------|---------------|\n")
        f.write("| **Splits** | Stratified `70%` Train, `15%` Validation, `15%` Test |\n")
        f.write("| **Resampling** | `SMOTEENN(n_jobs=-1)` on Training set only |\n")
        f.write("| **Feature Selection** | `LASSO (L1 LogisticRegression, saga solver, C=1.0)` |\n")
        f.write("| **Optimization** | Validation-set thresholding maximizing **F0.5** score, plus Default 0.5 baseline |\n\n")
        f.write("---\n\n")
        
        f.write("# 📊 Detailed Run Results by Size\n\n")
        
        for size in sizes:
            f.write(f"## 🔹 Dataset Size: {size:,}\n\n")
            for task in tasks:
                f.write(f"### Target Task: `{task.upper()}`\n\n")
                
                # Fetch actual rows used
                try:
                    actual_df = pd.read_csv(os.path.join(results_dir, 'actual_sizes_log.csv'))
                    actual_rows = actual_df[(actual_df['Requested_Size'] == size) & (actual_df['Task'] == task)]['Actual_Rows_Used'].values[0]
                    f.write(f"> **Actual Rows Available/Used:** {actual_rows:,}\n\n")
                except:
                    pass
                
                csv_path = os.path.join(results_dir, f"size_{size}", f"{task}_smoteenn_lasso_metrics.csv")
                if os.path.exists(csv_path):
                    df_metrics = pd.read_csv(csv_path)
                    
                    df_fmt = df_metrics.copy()
                    df_fmt['Accuracy'] = (df_fmt['Accuracy'] * 100).map('{:.2f}%'.format)
                    df_fmt['Precision'] = (df_fmt['Precision'] * 100).map('{:.2f}%'.format)
                    df_fmt['Recall'] = (df_fmt['Recall'] * 100).map('{:.2f}%'.format)
                    df_fmt['F1'] = df_fmt['F1'].map('{:.3f}'.format)
                    df_fmt['F0.5'] = df_fmt['F0.5'].map('{:.3f}'.format)
                    df_fmt['ROC-AUC'] = df_fmt['ROC-AUC'].map('{:.3f}'.format)
                    df_fmt['PR-AUC'] = df_fmt['PR-AUC'].map('{:.3f}'.format)
                    
                    f.write(df_fmt[['Model', 'Tuning', 'Threshold', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC', 'LASSO_Features']].to_markdown(index=False))
                    f.write("\n\n")
                    
                    # Conclusion based on F0.5 tuned best accuracy
                    tuned_df = df_metrics[df_metrics['Tuning'] == 'Tuned F0.5']
                    if len(tuned_df) > 0:
                        best_row = tuned_df.loc[tuned_df['Accuracy'].idxmax()]
                        f.write(f"#### 💡 Conclusion for {task.upper()} (Size: {size:,})\n")
                        f.write(f"The best tuned model was **{best_row['Model']}** (Acc: {best_row['Accuracy']*100:.2f}%, Prec: {best_row['Precision']*100:.2f}% at T={best_row['Threshold']:.2f}). ")
                        f.write(f"LASSO reduced features to {best_row['LASSO_Features']} and SMOTEENN adjusted training rows from {best_row['Train_Before_SMOTEENN']} to {best_row['Train_After_SMOTEENN']}.\n\n")
                else:
                    f.write("*No metrics available.*\n\n")
            f.write("---\n\n")
    print(f"\nReport fully generated at {report_path}")

if __name__ == "__main__":
    run_smoteenn_lasso_sizes()
