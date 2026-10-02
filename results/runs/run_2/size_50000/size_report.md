# 📊 Dataset Size Report: 50,000

> **Original Dataset Shape:** 1,048,575 rows, 21 columns

## 🛠️ Execution Strategies

| Strategy | Description |
|----------|-------------|
| **Data Sampling** | Stratified sampling ensures classes remain perfectly balanced proportional to the full dataset. |
| **Data Split** | `70%` Training, `15%` Validation, `15%` Testing. |
| **Imbalance Management** | **SMOTE** (Synthetic Minority Over-sampling Technique) synthesizes records for severe minority outcomes during training. |
| **Threshold Optimization** | Probability thresholds tuned on the Validation Set to maximize the **F0.5 Score**, aggressively prioritizing Precision/Accuracy. |

## 📈 Evaluation Results

### Target Task: `ICU`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.75 | 89.36%     | 29.20%      | 15.07%   | 0.199 |     0.751 |
| Decision Tree       |        0.69 | 89.65%     | 28.98%      | 12.48%   | 0.174 |     0.729 |
| Random Forest       |        0.3  | 80.04%     | 17.64%      | 34.86%   | 0.234 |     0.695 |
| XGBoost             |        0.43 | 83.25%     | 21.28%      | 33.79%   | 0.261 |     0.735 |

#### 💡 Conclusion for ICU
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **89.65%** and a precision of **28.98%**. The probability threshold was heavily adjusted (T=0.69) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

### Target Task: `INTUBED`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.68 | 79.65%     | 36.50%      | 22.29%   | 0.277 |     0.666 |
| Decision Tree       |        0.54 | 68.25%     | 27.45%      | 49.77%   | 0.354 |     0.658 |
| Random Forest       |        0.4  | 70.01%     | 24.80%      | 35.27%   | 0.291 |     0.623 |
| XGBoost             |        0.4  | 71.87%     | 28.56%      | 40.69%   | 0.336 |     0.658 |

#### 💡 Conclusion for INTUBED
The best performing model in terms of overall accuracy was **Logistic Regression**, achieving an accuracy of **79.65%** and a precision of **36.50%**. The probability threshold was heavily adjusted (T=0.68) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

### Target Task: `DEATH`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.9  | 93.40%     | 54.90%      | 56.00%   | 0.554 |     0.943 |
| Decision Tree       |        0.9  | 93.21%     | 53.72%      | 53.82%   | 0.538 |     0.897 |
| Random Forest       |        0.5  | 91.71%     | 44.43%      | 52.18%   | 0.48  |     0.914 |
| XGBoost             |        0.74 | 93.45%     | 58.04%      | 38.73%   | 0.465 |     0.938 |

#### 💡 Conclusion for DEATH
The best performing model in terms of overall accuracy was **XGBoost**, achieving an accuracy of **93.45%** and a precision of **58.04%**. The probability threshold was heavily adjusted (T=0.74) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

