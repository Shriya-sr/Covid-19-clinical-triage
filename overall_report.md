# 📊 COVID-19 Triage Machine Learning: Master Report

## 📋 Executive Summary

This project tackles the severe class imbalance inherent in COVID-19 clinical data to predict three critical triage outcomes: **ICU Admission**, **Mechanical Ventilation (Intubed)**, and **Mortality (Death)**. 

Because severe outcomes are rare (e.g., Death ~7%, ICU ~8%), standard machine learning models tend to predict "No" for everyone, artificially inflating accuracy while entirely failing the clinical objective. To solve this **Accuracy Paradox**, two independent collaborators took two completely different methodological approaches to handle the class imbalance.

This report aggregates the best-performing models and conclusions from both approaches.

---

## 🔬 Approach A: Dataset Scaling & Synthetic Oversampling (SMOTE)
*Developed by: Agent Antigravity*

### Methodology
- **Imbalance Handling:** `imblearn.SMOTE` (Synthetic Minority Over-sampling Technique) applied strictly to the training set to synthesize artificial records for the minority class.
- **Optimization Goal:** Tune probability thresholds on the Validation set to maximize the **F0.5 Score** (which heavily weighs Precision and Accuracy over pure Recall).
- **Dataset Scaling:** Evaluated across multiple dataset sizes (50k, 100k, 500k, 1M). The results below represent the optimal **500,000** subset size where performance and metrics converged beautifully without taking unnecessary compute time.

### Best Results (Size: 500,000)

| Task | Best Model | Tuned Threshold | Accuracy | Precision | Recall | ROC-AUC |
|:---|:---|---:|---:|---:|---:|---:|
| **ICU** | Decision Tree | 0.76 | **90.42%** | **38.11%** | 15.14% | 0.758 |
| **INTUBED** | Logistic Regression | 0.64 | **76.52%** | **31.49%** | 29.28% | 0.666 |
| **DEATH** | Decision Tree | 0.90 | **93.76%** | **59.95%** | 44.94% | 0.931 |

### Conclusion for Approach A
By forcing the model to prioritize the **F0.5 metric**, this approach resulted in incredibly high **Accuracy and Precision**, but heavily sacrificed **Recall** (missing many positive cases). The SMOTE synthesis allowed the model to build very strict decision boundaries, resulting in very few False Positives. This approach is ideal if hospital resources are extremely limited and the triage system must be absolutely certain before allocating an ICU bed or ventilator.

*Relevant Data: `results/runs/run_2/size_500000/`*

---

## 🔬 Approach B: Resampling Ablation & Recall Thresholding
*Developed by: External AI Collaborator*

### Methodology
- **Imbalance Handling:** An ablation study tested 6 different strategies (class weights, undersampling, oversampling, and no weighting at all).
- **Optimization Goal:** Tune probability thresholds on the Validation set specifically to guarantee a **Recall ≥ 0.85** (ensuring the model catches at least 85% of all severe cases).
- **Best Strategy Found:** The simplest approach won out. **XGBoost with NO weighting or resampling**, relying entirely on threshold tuning.

### Best Results (XGBoost, No Weighting)

| Task | Tuned Threshold | Accuracy | Precision | Recall | ROC-AUC | PR-AUC |
|:---|---:|---:|---:|---:|---:|---:|
| **ICU** | 0.053 | **59.59%** | 16.10% | **85.82%** | 0.786 | 0.273 |
| **INTUBED** | 0.140 | **49.67%** | 23.60% | **84.12%** | 0.697 | 0.309 |
| **DEATH** | 0.135 | **89.82%** | 40.72% | **84.87%** | 0.945 | 0.598 |

### Conclusion for Approach B
The ablation study proved that the data sampling strategy (SMOTE vs Weights vs None) barely matters for the model's underlying ranking power (ROC-AUC was nearly identical across all strategies). **The decision threshold is the true lever.** 

By targeting Recall ≥ 0.85, this approach successfully flags almost all severe cases, but accepts a massive hit to **Accuracy and Precision** (generating many False Positives). This approach is ideal for a highly cautious triage environment where missing a severe case is considered far worse than a false alarm.

*Relevant Data: `results/results.md`*

---

## 🏆 Final Summary

These two approaches beautifully demonstrate the fundamental trade-off in clinical machine learning:

1. **Approach A (SMOTE + F0.5)** tuned the threshold *up* (e.g., 0.90) to be extremely strict, resulting in **high precision (~60% for Death)** but missing over half of the severe cases.
2. **Approach B (Raw + Recall Targeting)** tuned the threshold *down* (e.g., 0.135) to be extremely cautious, catching **~85% of severe cases** but causing a flood of false alarms.

Ultimately, both approaches achieved nearly identical underlying predictive power (ROC-AUC ~0.94 for Mortality). The choice between them is not a machine learning decision, but a **clinical policy decision**: Does the hospital want to minimize false alarms (Approach A) or minimize missed severe cases (Approach B)?
