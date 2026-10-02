import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def load_and_clean_data(filepath="data/Covid Data.csv"):
    """Loads the dataset, cleans column names, and creates mortality target."""
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.lower()
    df['death'] = (df['date_died'] != '9999-99-99').astype(int)
    if 'clasiffication_final' in df.columns:
        df.rename(columns={'clasiffication_final': 'classification_final'}, inplace=True)
    return df

def preprocess_boolean_features(df):
    """
    Maps 1 (Yes) -> 1, 2 (No) -> 0.
    Maps 97, 98, 99 to np.nan
    """
    bool_cols = [
        'pneumonia', 'pregnant', 'diabetes', 'copd', 'asthma', 
        'inmsupr', 'hipertension', 'other_disease', 'cardiovascular', 
        'obesity', 'renal_chronic', 'tobacco', 'intubed', 'icu'
    ]
    df_clean = df.copy()
    for col in bool_cols:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].replace([97, 98, 99], np.nan)
            df_clean[col] = df_clean[col].replace(2, 0)
            
    if 'sex' in df_clean.columns:
        df_clean['sex'] = df_clean['sex'].replace(2, 0)
        
    return df_clean

def get_task_data(df, task='icu', subset_size=None, random_state=42):
    """
    Filters data and selects appropriate features/target for the given task.
    If subset_size is provided, it returns a stratified sample of that size.
    """
    df_clean = preprocess_boolean_features(df)
    
    features = [
        'sex', 'age', 'pregnant', 'diabetes', 'copd', 'asthma', 
        'inmsupr', 'hipertension', 'other_disease', 'cardiovascular', 
        'obesity', 'renal_chronic', 'tobacco', 'pneumonia', 
        'classification_final', 'usmer', 'medical_unit'
    ]
    
    if task == 'icu':
        df_task = df_clean[df_clean['patient_type'] == 2].copy()
        df_task = df_task.dropna(subset=['icu'])
        target_col = 'icu'
    elif task == 'intubed':
        df_task = df_clean[df_clean['patient_type'] == 2].copy()
        df_task = df_task.dropna(subset=['intubed'])
        target_col = 'intubed'
    elif task == 'death':
        df_task = df_clean.copy()
        target_col = 'death'
    else:
        raise ValueError("Invalid task. Must be 'icu', 'intubed', or 'death'.")
        
    # Handle subset_size
    if subset_size is not None and subset_size < len(df_task):
        df_task, _ = train_test_split(
            df_task, train_size=subset_size, stratify=df_task[target_col], random_state=random_state
        )
        
    return df_task[features], df_task[target_col]

def create_preprocessing_pipeline(X_train):
    """
    Creates a scikit-learn preprocessing pipeline.
    """
    numeric_features = ['age']
    categorical_features = ['classification_final', 'usmer', 'medical_unit']
    boolean_features = [col for col in X_train.columns if col not in numeric_features + categorical_features]
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    boolean_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('bool', boolean_transformer, boolean_features),
            ('cat', categorical_transformer, categorical_features)
        ])
        
    return preprocessor
