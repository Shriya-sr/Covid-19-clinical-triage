import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from preprocessing import create_preprocessing_pipeline

def get_models():
    """Returns a dictionary of uninitialized models with balanced class weights."""
    return {
        'Logistic Regression': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42, max_depth=10),
        'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100, n_jobs=-1),
        'XGBoost': XGBClassifier(scale_pos_weight=1, random_state=42, n_estimators=100, use_label_encoder=False, eval_metric='logloss')
    }

def train_models(X_train, y_train):
    """Trains all models and returns a dictionary of fitted pipelines."""
    models = get_models()
    fitted_pipelines = {}
    
    # Calculate scale_pos_weight for XGBoost to handle imbalance
    pos_cases = y_train.sum()
    neg_cases = len(y_train) - pos_cases
    if pos_cases > 0:
        scale_pos_weight = neg_cases / pos_cases
        models['XGBoost'].set_params(scale_pos_weight=scale_pos_weight)
        
    preprocessor = create_preprocessing_pipeline(X_train)
    
    for name, model in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        
    return fitted_pipelines
