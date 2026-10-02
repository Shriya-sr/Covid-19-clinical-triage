import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
import numpy as np

def evaluate_models(fitted_pipelines, X_test, y_test, task_name):
    """
    Evaluates models and returns a dataframe of metrics.
    Also plots and saves ROC, PR, and Confusion Matrices.
    """
    metrics = []
    
    os.makedirs(f'../results/figures/{task_name}', exist_ok=True)
    os.makedirs('../results/metrics', exist_ok=True)
    
    # Setup plots
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    
    for name, pipeline in fitted_pipelines.items():
        y_pred = pipeline.predict(X_test)
        if hasattr(pipeline.named_steps['classifier'], "predict_proba"):
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_prob = y_pred
            
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        
        metrics.append({
            'Task': task_name,
            'Model': name,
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
        plt.title(f'Confusion Matrix: {name} ({task_name})')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(f'../results/figures/{task_name}/{name.replace(" ", "_").lower()}_cm.png')
        plt.close()
        
    ax_roc.set_title(f'ROC Curve - {task_name.upper()}')
    fig_roc.savefig(f'../results/figures/{task_name}/roc_curve.png')
    plt.close(fig_roc)
    
    ax_pr.set_title(f'Precision-Recall Curve - {task_name.upper()}')
    fig_pr.savefig(f'../results/figures/{task_name}/pr_curve.png')
    plt.close(fig_pr)
    
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(f'../results/metrics/{task_name}_metrics.csv', index=False)
    
    return metrics_df

def extract_feature_importance(fitted_pipeline, X_columns):
    """
    Extracts feature importance from Random Forest or XGBoost models.
    Returns a sorted DataFrame.
    """
    classifier = fitted_pipeline.named_steps['classifier']
    preprocessor = fitted_pipeline.named_steps['preprocessor']
    
    # Get feature names after preprocessing
    # Numerical and Boolean features names are preserved
    # Categorical are one-hot encoded
    
    # Note: This is a simplified feature extraction that works well for simple imputers
    # and OHE without drops.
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
