# 📊 Dataset Size Report: 100,000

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
| Logistic Regression |        0.72 | 87.30%     | 25.74%      | 23.91%   | 0.248 |     0.746 |
| Decision Tree       |        0.67 | 89.83%     | 32.09%      | 14.47%   | 0.199 |     0.728 |
| Random Forest       |        0.25 | 77.83%     | 17.80%      | 42.35%   | 0.251 |     0.683 |
| XGBoost             |        0.51 | 84.95%     | 21.67%      | 27.49%   | 0.242 |     0.733 |

#### 💡 Conclusion for ICU
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **89.83%** and a precision of **32.09%**. The probability threshold was heavily adjusted (T=0.67) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

### Target Task: `INTUBED`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.66 | 77.59%     | 31.78%      | 24.66%   | 0.278 |     0.67  |
| Decision Tree       |        0.65 | 78.85%     | 34.42%      | 23.28%   | 0.278 |     0.673 |
| Random Forest       |        0.35 | 66.13%     | 23.92%      | 43.05%   | 0.308 |     0.615 |
| XGBoost             |        0.5  | 76.09%     | 30.29%      | 28.32%   | 0.293 |     0.666 |

#### 💡 Conclusion for INTUBED
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **78.85%** and a precision of **34.42%**. The probability threshold was heavily adjusted (T=0.65) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

### Target Task: `DEATH`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.9  | 93.33%     | 54.72%      | 53.22%   | 0.54  |     0.938 |
| Decision Tree       |        0.9  | 93.19%     | 53.64%      | 52.86%   | 0.532 |     0.907 |
| Random Forest       |        0.61 | 92.26%     | 47.32%      | 48.05%   | 0.477 |     0.908 |
| XGBoost             |        0.72 | 93.56%     | 57.36%      | 47.77%   | 0.521 |     0.933 |

#### 💡 Conclusion for DEATH
The best performing model in terms of overall accuracy was **XGBoost**, achieving an accuracy of **93.56%** and a precision of **57.36%**. The probability threshold was heavily adjusted (T=0.72) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

