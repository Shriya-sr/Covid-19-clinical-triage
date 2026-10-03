import os
import pandas as pd

results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../results/runs/smoteenn_lasso'))
report_path = os.path.join(results_dir, '../smoteennresults.md')

sizes = [50000, 100000, 500000]
tasks = ['icu', 'intubed', 'death']

with open(report_path, 'w', encoding='utf-8') as f:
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
                
                tuned_df = df_metrics[df_metrics['Tuning'] == 'Tuned F0.5']
                if len(tuned_df) > 0:
                    best_row = tuned_df.loc[tuned_df['Accuracy'].idxmax()]
                    f.write(f"#### 💡 Conclusion for {task.upper()} (Size: {size:,})\n")
                    f.write(f"The best tuned model was **{best_row['Model']}** (Acc: {best_row['Accuracy']*100:.2f}%, Prec: {best_row['Precision']*100:.2f}% at T={best_row['Threshold']:.2f}). ")
                    f.write(f"LASSO reduced features to {best_row['LASSO_Features']} and SMOTEENN adjusted training rows from {best_row['Train_Before_SMOTEENN']} to {best_row['Train_After_SMOTEENN']}.\n\n")
            else:
                f.write("*No metrics available.*\n\n")
        f.write("---\n\n")

print(f"Generated {report_path}")
