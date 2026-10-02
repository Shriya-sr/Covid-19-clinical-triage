# 🚀 Run Summary: `run_2`

## 📋 Overview
This batch executed the COVID-19 Triage Machine Learning pipeline sequentially across **4 distinct dataset scales** (50000, 100000, 500000, 1000000). The primary goal of this iteration was to resolve the 'Accuracy Paradox' by tuning probability thresholds for Precision/Accuracy (F0.5) instead of simple Recall (F1).

## 🏗️ Architecture Details

| Component | Configuration |
|-----------|---------------|
| **Splits** | Stratified `70%` Train, `15%` Validation, `15%` Test |
| **Resampling** | `imblearn.SMOTE` on the Training set |
| **Optimization** | Validation-set thresholding maximizing **F0.5** score |

---

# 📊 Detailed Run Results by Size

## 🔹 Dataset Size: 50,000

### Target Task: `ICU`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.75 | 89.36%     | 29.20%      | 15.07%   | 0.199 |     0.751 |
| Decision Tree       |        0.69 | 89.65%     | 28.98%      | 12.48%   | 0.174 |     0.729 |
| Random Forest       |        0.3  | 80.04%     | 17.64%      | 34.86%   | 0.234 |     0.695 |
| XGBoost             |        0.43 | 83.25%     | 21.28%      | 33.79%   | 0.261 |     0.735 |

#### 💡 Conclusion for ICU (Size: 50,000)
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **89.65%** and a precision of **28.98%**. The probability threshold was heavily adjusted (T=0.69) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

### Target Task: `INTUBED`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.68 | 79.65%     | 36.50%      | 22.29%   | 0.277 |     0.666 |
| Decision Tree       |        0.54 | 68.25%     | 27.45%      | 49.77%   | 0.354 |     0.658 |
| Random Forest       |        0.4  | 70.01%     | 24.80%      | 35.27%   | 0.291 |     0.623 |
| XGBoost             |        0.4  | 71.87%     | 28.56%      | 40.69%   | 0.336 |     0.658 |

#### 💡 Conclusion for INTUBED (Size: 50,000)
The best performing model in terms of overall accuracy was **Logistic Regression**, achieving an accuracy of **79.65%** and a precision of **36.50%**. The probability threshold was heavily adjusted (T=0.68) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

### Target Task: `DEATH`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.9  | 93.40%     | 54.90%      | 56.00%   | 0.554 |     0.943 |
| Decision Tree       |        0.9  | 93.21%     | 53.72%      | 53.82%   | 0.538 |     0.897 |
| Random Forest       |        0.5  | 91.71%     | 44.43%      | 52.18%   | 0.48  |     0.914 |
| XGBoost             |        0.74 | 93.45%     | 58.04%      | 38.73%   | 0.465 |     0.938 |

#### 💡 Conclusion for DEATH (Size: 50,000)
The best performing model in terms of overall accuracy was **XGBoost**, achieving an accuracy of **93.45%** and a precision of **58.04%**. The probability threshold was heavily adjusted (T=0.74) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

## 🔹 Dataset Size: 100,000

### Target Task: `ICU`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.72 | 87.30%     | 25.74%      | 23.91%   | 0.248 |     0.746 |
| Decision Tree       |        0.67 | 89.83%     | 32.09%      | 14.47%   | 0.199 |     0.728 |
| Random Forest       |        0.25 | 77.83%     | 17.80%      | 42.35%   | 0.251 |     0.683 |
| XGBoost             |        0.51 | 84.95%     | 21.67%      | 27.49%   | 0.242 |     0.733 |

#### 💡 Conclusion for ICU (Size: 100,000)
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **89.83%** and a precision of **32.09%**. The probability threshold was heavily adjusted (T=0.67) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

### Target Task: `INTUBED`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.66 | 77.59%     | 31.78%      | 24.66%   | 0.278 |     0.67  |
| Decision Tree       |        0.65 | 78.85%     | 34.42%      | 23.28%   | 0.278 |     0.673 |
| Random Forest       |        0.35 | 66.13%     | 23.92%      | 43.05%   | 0.308 |     0.615 |
| XGBoost             |        0.5  | 76.09%     | 30.29%      | 28.32%   | 0.293 |     0.666 |

#### 💡 Conclusion for INTUBED (Size: 100,000)
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **78.85%** and a precision of **34.42%**. The probability threshold was heavily adjusted (T=0.65) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

### Target Task: `DEATH`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.9  | 93.33%     | 54.72%      | 53.22%   | 0.54  |     0.938 |
| Decision Tree       |        0.9  | 93.19%     | 53.64%      | 52.86%   | 0.532 |     0.907 |
| Random Forest       |        0.61 | 92.26%     | 47.32%      | 48.05%   | 0.477 |     0.908 |
| XGBoost             |        0.72 | 93.56%     | 57.36%      | 47.77%   | 0.521 |     0.933 |

#### 💡 Conclusion for DEATH (Size: 100,000)
The best performing model in terms of overall accuracy was **XGBoost**, achieving an accuracy of **93.56%** and a precision of **57.36%**. The probability threshold was heavily adjusted (T=0.72) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

## 🔹 Dataset Size: 500,000

### Target Task: `ICU`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.76 | 89.97%     | 32.17%      | 13.17%   | 0.187 |     0.756 |
| Decision Tree       |        0.76 | 90.42%     | 38.11%      | 15.14%   | 0.217 |     0.758 |
| Random Forest       |        0.7  | 86.96%     | 21.99%      | 19.18%   | 0.205 |     0.699 |
| XGBoost             |        0.52 | 83.30%     | 22.08%      | 35.86%   | 0.273 |     0.753 |

#### 💡 Conclusion for ICU (Size: 500,000)
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **90.42%** and a precision of **38.11%**. The probability threshold was heavily adjusted (T=0.76) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

### Target Task: `INTUBED`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.64 | 76.52%     | 31.49%      | 29.28%   | 0.303 |     0.666 |
| Decision Tree       |        0.61 | 73.70%     | 30.29%      | 38.87%   | 0.34  |     0.677 |
| Random Forest       |        0.38 | 67.00%     | 25.16%      | 45.05%   | 0.323 |     0.634 |
| XGBoost             |        0.5  | 74.16%     | 30.01%      | 35.97%   | 0.327 |     0.674 |

#### 💡 Conclusion for INTUBED (Size: 500,000)
The best performing model in terms of overall accuracy was **Logistic Regression**, achieving an accuracy of **76.52%** and a precision of **31.49%**. The probability threshold was heavily adjusted (T=0.64) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

### Target Task: `DEATH`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.89 | 93.25%     | 53.98%      | 54.21%   | 0.541 |     0.937 |
| Decision Tree       |        0.9  | 93.76%     | 59.95%      | 44.94%   | 0.514 |     0.931 |
| Random Forest       |        0.82 | 92.79%     | 51.05%      | 42.70%   | 0.465 |     0.902 |
| XGBoost             |        0.81 | 93.66%     | 58.30%      | 47.68%   | 0.525 |     0.936 |

#### 💡 Conclusion for DEATH (Size: 500,000)
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **93.76%** and a precision of **59.95%**. The probability threshold was heavily adjusted (T=0.90) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

## 🔹 Dataset Size: 1,000,000

### Target Task: `ICU`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.76 | 89.97%     | 32.17%      | 13.17%   | 0.187 |     0.756 |
| Decision Tree       |        0.76 | 90.42%     | 38.11%      | 15.14%   | 0.217 |     0.758 |
| Random Forest       |        0.7  | 86.96%     | 21.99%      | 19.18%   | 0.205 |     0.699 |
| XGBoost             |        0.52 | 83.30%     | 22.08%      | 35.86%   | 0.273 |     0.753 |

#### 💡 Conclusion for ICU (Size: 1,000,000)
The best performing model in terms of overall accuracy was **Decision Tree**, achieving an accuracy of **90.42%** and a precision of **38.11%**. The probability threshold was heavily adjusted (T=0.76) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

### Target Task: `INTUBED`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.64 | 76.52%     | 31.49%      | 29.28%   | 0.303 |     0.666 |
| Decision Tree       |        0.61 | 73.70%     | 30.29%      | 38.87%   | 0.34  |     0.677 |
| Random Forest       |        0.38 | 67.00%     | 25.16%      | 45.05%   | 0.323 |     0.634 |
| XGBoost             |        0.5  | 74.16%     | 30.01%      | 35.97%   | 0.327 |     0.674 |

#### 💡 Conclusion for INTUBED (Size: 1,000,000)
The best performing model in terms of overall accuracy was **Logistic Regression**, achieving an accuracy of **76.52%** and a precision of **31.49%**. The probability threshold was heavily adjusted (T=0.64) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

### Target Task: `DEATH`

| Model               |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |
|:--------------------|------------:|:-----------|:------------|:---------|------:|----------:|
| Logistic Regression |        0.9  | 93.42%     | 55.45%      | 52.88%   | 0.541 |     0.938 |
| Decision Tree       |        0.9  | 93.70%     | 58.59%      | 48.04%   | 0.528 |     0.936 |
| Random Forest       |        0.88 | 93.00%     | 52.98%      | 41.29%   | 0.464 |     0.904 |
| XGBoost             |        0.86 | 93.71%     | 59.40%      | 45.32%   | 0.514 |     0.938 |

#### 💡 Conclusion for DEATH (Size: 1,000,000)
The best performing model in terms of overall accuracy was **XGBoost**, achieving an accuracy of **93.71%** and a precision of **59.40%**. The probability threshold was heavily adjusted (T=0.86) to enforce stricter criteria for predicting positive cases, mitigating the high volume of false positives typically seen in highly imbalanced clinical data.

---

