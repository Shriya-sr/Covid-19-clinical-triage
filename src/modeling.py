import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
# Use imblearn pipeline to support SMOTE
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from preprocessing import create_preprocessing_pipeline

def get_models():
    """Returns a dictionary of uninitialized models."""
    # We remove class_weight='balanced' since we will use SMOTE
    return {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1),
        'XGBoost': XGBClassifier(random_state=42, n_estimators=100, use_label_encoder=False, eval_metric='logloss')
    }

def train_models(X_train, y_train):
    """Trains all models with SMOTE and returns a dictionary of fitted pipelines."""
    models = get_models()
    fitted_pipelines = {}
    
    preprocessor = create_preprocessing_pipeline(X_train)
    smote = SMOTE(random_state=42)
    
    for name, model in models.items():
        print(f"Training {name} with SMOTE...")
        # Note: imblearn Pipeline allows SMOTE as a step
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor), 
            ('smote', smote),
            ('classifier', model)
        ])
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        
    return fitted_pipelines
