# 📊 Dataset Size Report: 500,000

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
| Logistic Regression |        0.76 | 89.97%     | 32.17%      | 13.17%   | 0.187 |     0.756 |
| Decision Tree       |        0.76 | 90.42%     | 38.11%      | 15.14%   | 0.217 |     0.758 |
| Random Forest       |        0.7  | 86.96%     | 21.99%      | 19.18%   | 0.205 |     0.699 |
| XGBoost             |        0.52 | 83.30%     | 22.08%      | 35.86%   | 0.273 |     0.753 |

#### 💡 Conclusion for ICU
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **90.42%** and a precision of **38.11%**. The probability threshold was heavily adjusted (T=0.76) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

### Target Task: `INTUBED`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.64 | 76.52%     | 31.49%      | 29.28%   | 0.303 |     0.666 |
| Decision Tree       |        0.61 | 73.70%     | 30.29%      | 38.87%   | 0.34  |     0.677 |
| Random Forest       |        0.38 | 67.00%     | 25.16%      | 45.05%   | 0.323 |     0.634 |
| XGBoost             |        0.5  | 74.16%     | 30.01%      | 35.97%   | 0.327 |     0.674 |

#### 💡 Conclusion for INTUBED
The best performing model in terms of overall accuracy was **Logistic Regression**, achieving an accuracy of **76.52%** and a precision of **31.49%**. The probability threshold was heavily adjusted (T=0.64) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

### Target Task: `DEATH`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.89 | 93.25%     | 53.98%      | 54.21%   | 0.541 |     0.937 |
| Decision Tree       |        0.9  | 93.76%     | 59.95%      | 44.94%   | 0.514 |     0.931 |
| Random Forest       |        0.82 | 92.79%     | 51.05%      | 42.70%   | 0.465 |     0.902 |
| XGBoost             |        0.81 | 93.66%     | 58.30%      | 47.68%   | 0.525 |     0.936 |

#### 💡 Conclusion for DEATH
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **93.76%** and a precision of **59.95%**. The probability threshold was heavily adjusted (T=0.90) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

