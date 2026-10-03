import os
import sys
import pandas as pd
import numpy as np
import joblib
import random
import time

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from preprocessing import load_and_clean_data, preprocess_boolean_features

# Hide XGBoost warnings
import warnings
warnings.filterwarnings('ignore')

def print_table():
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../results'))
    run2_dir_500k = os.path.join(results_dir, 'runs/run_2/size_500000')
    run2_dir_1m = os.path.join(results_dir, 'runs/run_2/size_1000000')
    smoteenn_dir = os.path.join(results_dir, 'runs/smoteenn_lasso/size_500000')
    
    print("\n" + "="*70)
    print(" 📊 500k EVALUATION: Standard SMOTE vs SMOTEENN + LASSO (XGBoost)")
    print("="*70)
    print(f"{'Target':<10} | {'Pipeline':<20} | {'ROC-AUC':<8} | {'PR-AUC':<8}")
    print("-" * 55)
    
    thresholds = {}
    
    for task in ['death', 'icu', 'intubed']:
        try:
            # Print 500k comparison
            df2_500k = pd.read_csv(os.path.join(run2_dir_500k, f'{task}_metrics.csv'))
            dfs_500k = pd.read_csv(os.path.join(smoteenn_dir, f'{task}_smoteenn_lasso_metrics.csv'))
            
            r2_500k = df2_500k[df2_500k['Model'] == 'XGBoost'].iloc[0]
            rs_500k = dfs_500k[(dfs_500k['Model'] == 'XGBoost') & (dfs_500k['Tuning'] == 'Tuned F0.5')].iloc[0]
            
            print(f"{task.upper():<10} | {'Standard SMOTE':<20} | {r2_500k['ROC-AUC']:.3f}    | {r2_500k['PR-AUC']:.3f}")
            print(f"{'':<10} | {'SMOTEENN + LASSO':<20} | {rs_500k['ROC-AUC']:.3f}    | {rs_500k['PR-AUC']:.3f}")
            print("-" * 55)
            
            # Save threshold for live inference from 1M run
            df2_1m = pd.read_csv(os.path.join(run2_dir_1m, f'{task}_metrics.csv'))
            r2_1m = df2_1m[df2_1m['Model'] == 'XGBoost'].iloc[0]
            thresholds[task] = r2_1m['Threshold']
        except Exception as e:
            thresholds[task] = 0.5 # fallback
            
    return thresholds

def get_input(prompt, default, map_func=None):
    while True:
        val = input(f"{prompt} [{default}]: ").strip().lower()
        if not val:
            return default if map_func is None else map_func(str(default).lower())
        try:
            if map_func:
                return map_func(val)
            return val
        except ValueError:
            print("Invalid input, please try again.")

def bool_map(v):
    if v in ['y', 'yes', '1']: return 1
    if v in ['n', 'no', '0']: return 0
    raise ValueError

def sex_map(v):
    if v in ['f', 'female']: return 1
    if v in ['m', 'male']: return 0
    raise ValueError

def manual_entry():
    print("\n--- Manual Patient Entry ---")
    age = get_input("Age (years)", 45, int)
    sex = get_input("Sex (m/f)", 'f', sex_map)
    hosp = get_input("Is the patient hospitalized? (y/n)", 'n', bool_map)
    
    preg = 0
    if sex == 1:
        preg = get_input("Pregnant? (y/n)", 'n', bool_map)
        
    diab = get_input("Diabetes? (y/n)", 'n', bool_map)
    copd = get_input("COPD? (y/n)", 'n', bool_map)
    asthma = get_input("Asthma? (y/n)", 'n', bool_map)
    inmsupr = get_input("Immunosuppressed? (y/n)", 'n', bool_map)
    hyper = get_input("Hypertension? (y/n)", 'n', bool_map)
    other = get_input("Other disease? (y/n)", 'n', bool_map)
    cardio = get_input("Cardiovascular disease? (y/n)", 'n', bool_map)
    obese = get_input("Obesity? (y/n)", 'n', bool_map)
    renal = get_input("Renal chronic disease? (y/n)", 'n', bool_map)
    tobacco = get_input("Tobacco use? (y/n)", 'n', bool_map)
    pneumonia = get_input("Pneumonia? (y/n)", 'n', bool_map)
    
    class_fin = get_input("COVID Classification (1-7, 1-3 is confirmed)", 3, int)
    usmer = get_input("Medical unit level (1, 2)", 1, int)
    med_unit = get_input("Hospital ID (1-13)", 1, int)
    
    cols = ['sex', 'age', 'pregnant', 'diabetes', 'copd', 'asthma', 'inmsupr', 'hipertension', 
            'other_disease', 'cardiovascular', 'obesity', 'renal_chronic', 'tobacco', 'pneumonia', 
            'classification_final', 'usmer', 'medical_unit']
    
    data = [sex, age, preg, diab, copd, asthma, inmsupr, hyper, other, cardio, obese, renal, tobacco, pneumonia, class_fin, usmer, med_unit]
    df = pd.DataFrame([data], columns=cols)
    return df, hosp, None

def random_patient(df_clean, random_state):
    print("\n--- Random Unseen Patient ---")
    patient = df_clean.sample(1, random_state=random_state)
    hosp = 1 if patient['patient_type'].values[0] == 2 else 0
    
    cols = ['sex', 'age', 'pregnant', 'diabetes', 'copd', 'asthma', 'inmsupr', 'hipertension', 
            'other_disease', 'cardiovascular', 'obesity', 'renal_chronic', 'tobacco', 'pneumonia', 
            'classification_final', 'usmer', 'medical_unit']
    
    # Print summary of patient
    sex_str = "Female" if patient['sex'].values[0] == 1 else "Male"
    age = patient['age'].values[0]
    comorbids = []
    for c in ['diabetes', 'hipertension', 'obesity', 'pneumonia']:
        if patient[c].values[0] == 1: comorbids.append(c.title())
    comorbid_str = ", ".join(comorbids) if comorbids else "None"
    
    print(f"Patient: {age} yr old {sex_str}.")
    print(f"Hospitalized: {'Yes' if hosp else 'No'}")
    print(f"Key Conditions: {comorbid_str}")
    
    true_outcomes = {
        'death': patient['death'].values[0],
        'icu': patient['icu'].values[0] if hosp else 0,
        'intubed': patient['intubed'].values[0] if hosp else 0
    }
    
    return patient[cols], hosp, true_outcomes

def evaluate_patient(df, hosp, models, thresholds, true_outcomes=None):
    print("\n>>> TRIAGE RESULTS <<<")
    
    tasks_to_run = ['death']
    if hosp == 1:
        tasks_to_run.extend(['icu', 'intubed'])
    else:
        print("Patient not hospitalized. Skipping ICU and Intubation risk assessment.")
        
    for task in tasks_to_run:
        if task not in models:
            continue
        prob = models[task].predict_proba(df)[0][1]
        thr = thresholds[task]
        risk_pct = prob * 100
        decision = "HIGH RISK 🔴" if prob >= thr else "LOW RISK 🟢"
        
        print(f"\n[{task.upper()}] Risk Score: {risk_pct:.1f}% (Threshold: {thr*100:.1f}%)")
        print(f"Decision: {decision}")
        
        if true_outcomes is not None:
            actual = "Occurred 🔴" if true_outcomes[task] == 1 else "Did not occur 🟢"
            print(f"Actual Outcome: {actual}")

def main():
    print("Initializing LIVE DEMO...")
    thresholds = print_table()
    
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../models'))
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../data/Covid Data.csv'))
    
    # Load Models
    models = {}
    for task in ['death', 'icu', 'intubed']:
        try:
            models[task] = joblib.load(os.path.join(models_dir, f'xgboost_{task}.joblib'))
        except:
            print(f"Warning: Model for {task} not found. Run setup_demo_models.py first.")
            
    # Load data for random sampling
    df_raw = load_and_clean_data(data_path)
    df_clean = preprocess_boolean_features(df_raw)
    
    rand_seed = 42
    
    while True:
        print("\n" + "="*50)
        print("COVID-19 PATIENT TRIAGE - INTERACTIVE DEMO")
        print("Note: This is a student ML project, NOT actual medical advice.")
        print("="*50)
        print("[1] Enter a patient manually")
        print("[2] Load a random unseen test patient")
        print("[3] Quit")
        
        choice = input("Select an option [1/2/3]: ").strip()
        
        if choice == '3':
            print("Exiting demo. Goodbye!")
            break
        elif choice == '1':
            patient_df, hosp, _ = manual_entry()
            evaluate_patient(patient_df, hosp, models, thresholds)
        elif choice == '2':
            patient_df, hosp, true_outcomes = random_patient(df_clean, rand_seed)
            rand_seed += 1
            evaluate_patient(patient_df, hosp, models, thresholds, true_outcomes)
            time.sleep(1)
        else:
            print("Invalid choice.")

if __name__ == '__main__':
    main()
