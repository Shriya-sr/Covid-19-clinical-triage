import os
import sys
import joblib
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# Add src to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from preprocessing import load_and_clean_data, get_task_data, create_preprocessing_pipeline

import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

def setup_models():
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../models'))
    os.makedirs(models_dir, exist_ok=True)
    
    # Remove old 50k models
    for f in os.listdir(models_dir):
        if f.endswith('.joblib'):
            os.remove(os.path.join(models_dir, f))
    
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../data/Covid Data.csv'))
    print("Loading data for model training...")
    df = load_and_clean_data(data_path)
    
    tasks = ['death', 'icu', 'intubed']
    size = 1000000  # Matched to run_2 size_1000000
    
    for task in tasks:
        print(f"\nTraining XGBoost for {task.upper()} on max {size} rows...")
        X, y = get_task_data(df, task=task, subset_size=size, random_state=42)
        print(f"Data shape extracted: X={X.shape}, y={y.shape}")
        
        # 70/15/15 Split exactly as in run_pipeline.py
        X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1764, random_state=42, stratify=y_train_val)
        
        preprocessor = create_preprocessing_pipeline(X_train)
        smote = SMOTE(random_state=42)
        # Same hyperparameters as run_2
        classifier = XGBClassifier(random_state=42, n_estimators=100, use_label_encoder=False, eval_metric='logloss', n_jobs=-1)
        
        pipeline = ImbPipeline(steps=[
            ('preprocessor', preprocessor), 
            ('smote', smote),
            ('classifier', classifier)
        ])
        
        start_time = time.time()
        pipeline.fit(X_train, y_train)
        end_time = time.time()
        
        print(f"Training time: {end_time - start_time:.2f} seconds")
        
        # Verification: evaluate on test set
        preds = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, preds)
        print(f"Test ROC-AUC Verification: {auc:.4f}")
        
        model_path = os.path.join(models_dir, f'xgboost_{task}.joblib')
        joblib.dump(pipeline, model_path)
        file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"Saved {model_path} (Size: {file_size_mb:.2f} MB)")

if __name__ == '__main__':
    setup_models()
