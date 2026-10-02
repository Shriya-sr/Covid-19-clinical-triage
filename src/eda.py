import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import load_and_clean_data, preprocess_boolean_features
import scipy.stats as stats
import numpy as np

def create_figures_dir():
    os.makedirs('../results/figures', exist_ok=True)

def plot_distributions(df):
    plt.figure(figsize=(10, 6))
    sns.histplot(df['age'], bins=30, kde=True, color='skyblue')
    plt.title('Age Distribution')
    plt.xlabel('Age')
    plt.ylabel('Count')
    plt.savefig('../results/figures/age_distribution.png')
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='sex', palette='Set2')
    plt.title('Sex Distribution (1=Female, 0=Male)')
    plt.savefig('../results/figures/sex_distribution.png')
    plt.close()
    
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x='classification_final', palette='viridis')
    plt.title('COVID Classification Distribution')
    plt.savefig('../results/figures/classification_distribution.png')
    plt.close()

def plot_comorbidities(df):
    comorbidities = ['diabetes', 'copd', 'asthma', 'inmsupr', 'hipertension', 
                     'other_disease', 'cardiovascular', 'obesity', 'renal_chronic', 'tobacco']
    
    counts = df[comorbidities].sum().sort_values(ascending=False)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=counts.values, y=counts.index, palette='rocket')
    plt.title('Prevalence of Comorbidities')
    plt.xlabel('Count')
    plt.savefig('../results/figures/comorbidities_prevalence.png')
    plt.close()

def plot_outcomes(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.countplot(data=df, x='icu', ax=axes[0], palette='pastel')
    axes[0].set_title('ICU Admission (0=No, 1=Yes)')
    
    sns.countplot(data=df, x='intubed', ax=axes[1], palette='pastel')
    axes[1].set_title('Mechanical Ventilation (0=No, 1=Yes)')
    
    sns.countplot(data=df, x='death', ax=axes[2], palette='pastel')
    axes[2].set_title('Mortality (0=No, 1=Yes)')
    
    plt.tight_layout()
    plt.savefig('../results/figures/outcomes_distribution.png')
    plt.close()

def point_biserial_corr(df, binary_target, continuous_var):
    # drop nas for correlation
    df_temp = df[[binary_target, continuous_var]].dropna()
    corr, p_value = stats.pointbiserialr(df_temp[binary_target], df_temp[continuous_var])
    return corr

def cramers_v(confusion_matrix):
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    kcorr = k - ((k-1)**2)/(n-1)
    if min((kcorr-1), (rcorr-1)) == 0:
        return 0.0
    return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))

def association_analysis(df):
    targets = ['icu', 'intubed', 'death']
    comorbidities = ['diabetes', 'copd', 'asthma', 'inmsupr', 'hipertension', 
                     'other_disease', 'cardiovascular', 'obesity', 'renal_chronic', 'tobacco', 'pneumonia']
    
    results = []
    
    for target in targets:
        # Age correlation
        age_corr = point_biserial_corr(df, target, 'age')
        results.append({'Target': target, 'Feature': 'age', 'Method': 'Point-Biserial', 'Value': age_corr})
        
        for feature in comorbidities:
            temp = df[[target, feature]].dropna()
            if len(temp) == 0:
                continue
            confusion_matrix = pd.crosstab(temp[target], temp[feature])
            v = cramers_v(confusion_matrix)
            results.append({'Target': target, 'Feature': feature, 'Method': "Cramer's V", 'Value': v})
            
    res_df = pd.DataFrame(results)
    res_df.to_csv('../results/metrics/association_analysis.csv', index=False)
    
    return res_df

if __name__ == "__main__":
    create_figures_dir()
    os.makedirs('../results/metrics', exist_ok=True)
    df = load_and_clean_data("../data/Covid Data.csv")
    df_clean = preprocess_boolean_features(df)
    
    print("Plotting distributions...")
    plot_distributions(df_clean)
    plot_comorbidities(df_clean)
    plot_outcomes(df_clean)
    
    print("Performing association analysis...")
    assoc_df = association_analysis(df_clean)
    print("Association Analysis saved to results/metrics/association_analysis.csv")
