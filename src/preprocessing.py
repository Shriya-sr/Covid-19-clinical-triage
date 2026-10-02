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
    # Lowercase column names
    df.columns = df.columns.str.lower()
    
    # Create target for mortality
    df['death'] = (df['date_died'] != '9999-99-99').astype(int)
    
    # Fix typo in classification
    if 'clasiffication_final' in df.columns:
        df.rename(columns={'clasiffication_final': 'classification_final'}, inplace=True)
        
    return df

def preprocess_boolean_features(df):
    """
    Maps 1 (Yes) -> 1, 2 (No) -> 0.
    Maps 97, 98, 99 to np.nan
    """
    # boolean columns based on dataset description
    bool_cols = [
        'pneumonia', 'pregnant', 'diabetes', 'copd', 'asthma', 
        'inmsupr', 'hipertension', 'other_disease', 'cardiovascular', 
        'obesity', 'renal_chronic', 'tobacco', 'intubed', 'icu'
    ]
    
    df_clean = df.copy()
    for col in bool_cols:
        if col in df_clean.columns:
            # Map 97, 98, 99 to NaN
            df_clean[col] = df_clean[col].replace([97, 98, 99], np.nan)
            # Map 2 (No) to 0, 1 (Yes) stays 1
            df_clean[col] = df_clean[col].replace(2, 0)
            
    # Sex is 1=Female, 2=Male. We can leave it or map to 0/1. Let's map 2 to 0 (Female=1, Male=0)
    if 'sex' in df_clean.columns:
        df_clean['sex'] = df_clean['sex'].replace(2, 0)
        
    return df_clean

def get_task_data(df, task='icu'):
    """
    Filters data and selects appropriate features/target for the given task.
    task can be 'icu', 'intubed', or 'death'.
    """
    df_clean = preprocess_boolean_features(df)
    
    features = [
        'sex', 'age', 'pregnant', 'diabetes', 'copd', 'asthma', 
        'inmsupr', 'hipertension', 'other_disease', 'cardiovascular', 
        'obesity', 'renal_chronic', 'tobacco', 'pneumonia', 
        'classification_final', 'usmer', 'medical_unit'
    ]
    
    if task == 'icu':
        # Only hospitalized patients for ICU
        df_task = df_clean[df_clean['patient_type'] == 2].copy()
        # Drop rows where target is missing
        df_task = df_task.dropna(subset=['icu'])
        X = df_task[features]
        y = df_task['icu']
    elif task == 'intubed':
        # Only hospitalized patients for Intubation
        df_task = df_clean[df_clean['patient_type'] == 2].copy()
        df_task = df_task.dropna(subset=['intubed'])
        X = df_task[features]
        y = df_task['intubed']
    elif task == 'death':
        # All patients can be used for death prediction
        df_task = df_clean.copy()
        X = df_task[features]
        y = df_task['death']
    else:
        raise ValueError("Invalid task. Must be 'icu', 'intubed', or 'death'.")
        
    return X, y

def create_preprocessing_pipeline(X_train):
    """
    Creates a scikit-learn preprocessing pipeline based on training data.
    """
    numeric_features = ['age']
    categorical_features = ['classification_final', 'usmer', 'medical_unit']
    boolean_features = [col for col in X_train.columns if col not in numeric_features + categorical_features]
    
    # Impute missing values
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # For boolean, use most frequent
    boolean_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])
    
    # For categorical, one hot encode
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

if __name__ == "__main__":
    df = load_and_clean_data("../data/Covid Data.csv")
    print(df.shape)
    X, y = get_task_data(df, task='icu')
    print(f"ICU task shapes: X={X.shape}, y={y.shape}")
