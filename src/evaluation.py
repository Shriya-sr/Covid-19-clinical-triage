import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, fbeta_score
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
import numpy as np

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

def evaluate_models(fitted_pipelines, X_val, y_val, X_test, y_test, task_name, output_dir):
    """
    Evaluates models using threshold tuning on Val set, then scoring on Test set.
    """
    metrics = []
    
    fig_dir = os.path.join(output_dir, 'figures', task_name)
    os.makedirs(fig_dir, exist_ok=True)
    
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    
    for name, pipeline in fitted_pipelines.items():
        # 1. Get Validation Probabilities
        if hasattr(pipeline.named_steps['classifier'], "predict_proba"):
            y_val_prob = pipeline.predict_proba(X_val)[:, 1]
            y_test_prob = pipeline.predict_proba(X_test)[:, 1]
            
            # Tune threshold
            opt_threshold = optimize_threshold(y_val, y_val_prob)
            y_pred = (y_test_prob >= opt_threshold).astype(int)
            y_prob = y_test_prob
        else:
            y_pred = pipeline.predict(X_test)
            y_prob = y_pred
            opt_threshold = 0.5
            
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        
        metrics.append({
            'Task': task_name,
            'Model': name,
            'Threshold': round(opt_threshold, 3),
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1': f1,
            'ROC-AUC': roc_auc,
            'PR-AUC': pr_auc
        })
        
        # Plot ROC and PR
        RocCurveDisplay.from_predictions(y_test, y_prob, name=name, ax=ax_roc)
        PrecisionRecallDisplay.from_predictions(y_test, y_prob, name=name, ax=ax_pr)
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix: {name} (T={opt_threshold:.2f})')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(os.path.join(fig_dir, f'{name.replace(" ", "_").lower()}_cm.png'))
        plt.close()
        
    ax_roc.set_title(f'ROC Curve - {task_name.upper()}')
    fig_roc.savefig(os.path.join(fig_dir, 'roc_curve.png'))
    plt.close(fig_roc)
    
    ax_pr.set_title(f'Precision-Recall Curve - {task_name.upper()}')
    fig_pr.savefig(os.path.join(fig_dir, 'pr_curve.png'))
    plt.close(fig_pr)
    
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(os.path.join(output_dir, f'{task_name}_metrics.csv'), index=False)
    
    return metrics_df

def extract_feature_importance(fitted_pipeline, X_columns):
    classifier = fitted_pipeline.named_steps['classifier']
    preprocessor = fitted_pipeline.named_steps['preprocessor']
    
    try:
        cat_features = preprocessor.transformers_[2][1].named_steps['onehot'].get_feature_names_out(preprocessor.transformers_[2][2])
        num_features = preprocessor.transformers_[0][2]
        bool_features = preprocessor.transformers_[1][2]
        all_features = list(num_features) + list(bool_features) + list(cat_features)
        
        importances = classifier.feature_importances_
        
        df_imp = pd.DataFrame({'Feature': all_features, 'Importance': importances})
        return df_imp.sort_values(by='Importance', ascending=False)
    except Exception as e:
        print(f"Could not extract feature importance: {e}")
        return None
