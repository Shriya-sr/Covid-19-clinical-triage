import os
import sys
import time
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from preprocessing import load_and_clean_data, get_task_data, create_preprocessing_pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

def run_profiling():
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/Covid Data.csv'))
    print("Loading data...")
    df = load_and_clean_data(data_path)

    # 500k size, DEATH task
    print("\nPreparing DEATH data (subset_size=500000)...")
    X, y = get_task_data(df, task='death', subset_size=500000)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1764, random_state=42, stratify=y_train_val)

    preprocessor = create_preprocessing_pipeline(X_train)
    X_train_prep = preprocessor.fit_transform(X_train)

    # Time SMOTE
    print("\n--- Running SMOTE ---")
    t0 = time.time()
    smote = SMOTE(random_state=42)
    X_smote, y_smote = smote.fit_resample(X_train_prep, y_train)
    t1 = time.time()
    print(f"SMOTE time: {t1-t0:.2f} seconds.")
    print(f"Rows went from {len(X_train_prep)} to {len(X_smote)}")

    # Time ENN
    print("\n--- Running ENN ---")
    t2 = time.time()
    enn = EditedNearestNeighbours(n_jobs=-1)
    X_res, y_res = enn.fit_resample(X_smote, y_smote)
    t3 = time.time()
    print(f"ENN time: {t3-t2:.2f} seconds.")
    print(f"Rows went from {len(X_smote)} to {len(X_res)}")


if __name__ == "__main__":
    run_profiling()
