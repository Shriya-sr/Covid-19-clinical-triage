# 🚀 Run Summary: SMOTEENN + LASSO

## 📋 Overview
This batch executed the SMOTEENN + LASSO pipeline sequentially across 3 distinct dataset sizes (50k, 100k, 500k). Size 1,000,000 was deliberately excluded because ENN's $O(N^2)$ scaling makes it computationally prohibitive for this dataset. Additionally, the `ICU` and `INTUBED` targets are capped at exactly 200,031 available rows (the total number of hospitalized patients), meaning sizes beyond 500k would yield identical data for those tasks anyway.

It evaluates both the default (0.5) threshold and F0.5-tuned threshold, alongside feature reduction tracking.

## 🏗️ Architecture Details

| Component | Configuration |
|-----------|---------------|
| **Splits** | Stratified `70%` Train, `15%` Validation, `15%` Test |
| **Resampling** | `SMOTEENN(n_jobs=-1)` on Training set only |
| **Feature Selection** | `LASSO (L1 LogisticRegression, saga solver, C=1.0)` |
| **Optimization** | Validation-set thresholding maximizing **F0.5** score, plus Default 0.5 baseline |

---

# 📊 Detailed Run Results by Size

## 🔹 Dataset Size: 50,000

### Target Task: `ICU`

> **Actual Rows Available/Used:** 50,000

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 74.77%     | 19.14%      | 58.30%   | 0.288 |     0.753 |    0.218 |               33 |
| Logistic Regression | Tuned F0.5  |        0.64 | 87.84%     | 24.45%      | 18.57%   | 0.211 |     0.753 |    0.218 |               33 |
| Decision Tree       | Default 0.5 |        0.5  | 84.99%     | 21.92%      | 27.85%   | 0.245 |     0.725 |    0.184 |               33 |
| Decision Tree       | Tuned F0.5  |        0.67 | 89.85%     | 29.53%      | 11.42%   | 0.165 |     0.725 |    0.184 |               33 |
| Random Forest       | Default 0.5 |        0.5  | 88.45%     | 21.53%      | 12.02%   | 0.154 |     0.648 |    0.152 |               33 |
| Random Forest       | Tuned F0.5  |        0.22 | 84.31%     | 18.37%      | 22.98%   | 0.204 |     0.648 |    0.152 |               33 |
| XGBoost             | Default 0.5 |        0.5  | 90.53%     | 32.45%      | 7.46%    | 0.121 |     0.755 |    0.21  |               33 |
| XGBoost             | Tuned F0.5  |        0.21 | 81.91%     | 22.13%      | 42.31%   | 0.291 |     0.755 |    0.21  |               33 |

#### 💡 Conclusion for ICU (Size: 50,000)
The best tuned model was **Decision Tree** (Acc: 89.85%, Prec: 29.53% at T=0.67). LASSO reduced features to 33 and SMOTEENN adjusted training rows from 35003 to 51842.

### Target Task: `INTUBED`

> **Actual Rows Available/Used:** 50,000

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 78.85%     | 33.80%      | 21.98%   | 0.266 |     0.668 |    0.284 |               32 |
| Logistic Regression | Tuned F0.5  |        0.38 | 70.12%     | 28.48%      | 47.02%   | 0.355 |     0.668 |    0.284 |               32 |
| Decision Tree       | Default 0.5 |        0.5  | 79.20%     | 31.83%      | 16.72%   | 0.219 |     0.652 |    0.259 |               32 |
| Decision Tree       | Tuned F0.5  |        0.39 | 75.83%     | 30.02%      | 28.85%   | 0.294 |     0.652 |    0.259 |               32 |
| Random Forest       | Default 0.5 |        0.5  | 78.96%     | 23.09%      | 8.78%    | 0.127 |     0.583 |    0.216 |               32 |
| Random Forest       | Tuned F0.5  |        0.14 | 71.40%     | 24.31%      | 30.15%   | 0.269 |     0.583 |    0.216 |               32 |
| XGBoost             | Default 0.5 |        0.5  | 82.15%     | 31.17%      | 1.83%    | 0.035 |     0.665 |    0.273 |               32 |
| XGBoost             | Tuned F0.5  |        0.19 | 74.13%     | 28.69%      | 32.37%   | 0.304 |     0.665 |    0.273 |               32 |

#### 💡 Conclusion for INTUBED (Size: 50,000)
The best tuned model was **Decision Tree** (Acc: 75.83%, Prec: 30.02% at T=0.39). LASSO reduced features to 32 and SMOTEENN adjusted training rows from 35003 to 41737.

### Target Task: `DEATH`

> **Actual Rows Available/Used:** 50,000

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 89.72%     | 40.42%      | 84.73%   | 0.547 |     0.944 |    0.568 |               32 |
| Logistic Regression | Tuned F0.5  |        0.88 | 93.33%     | 54.40%      | 56.18%   | 0.553 |     0.944 |    0.568 |               32 |
| Decision Tree       | Default 0.5 |        0.5  | 90.21%     | 41.39%      | 80.36%   | 0.546 |     0.899 |    0.485 |               32 |
| Decision Tree       | Tuned F0.5  |        0.9  | 93.20%     | 54.05%      | 48.55%   | 0.511 |     0.899 |    0.485 |               32 |
| Random Forest       | Default 0.5 |        0.5  | 92.67%     | 50.00%      | 45.27%   | 0.475 |     0.909 |    0.444 |               32 |
| Random Forest       | Tuned F0.5  |        0.52 | 92.75%     | 50.63%      | 44.00%   | 0.471 |     0.909 |    0.444 |               32 |
| XGBoost             | Default 0.5 |        0.5  | 93.20%     | 53.41%      | 56.91%   | 0.551 |     0.944 |    0.567 |               32 |
| XGBoost             | Tuned F0.5  |        0.69 | 93.55%     | 59.71%      | 36.91%   | 0.456 |     0.944 |    0.567 |               32 |

#### 💡 Conclusion for DEATH (Size: 50,000)
The best tuned model was **XGBoost** (Acc: 93.55%, Prec: 59.71% at T=0.69). LASSO reduced features to 32 and SMOTEENN adjusted training rows from 35003 to 59577.

---

## 🔹 Dataset Size: 100,000

### Target Task: `ICU`

> **Actual Rows Available/Used:** 100,000

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 77.46%     | 19.75%      | 51.41%   | 0.285 |     0.744 |    0.222 |               34 |
| Logistic Regression | Tuned F0.5  |        0.64 | 88.68%     | 28.78%      | 19.88%   | 0.235 |     0.744 |    0.222 |               34 |
| Decision Tree       | Default 0.5 |        0.5  | 79.17%     | 21.11%      | 50.42%   | 0.298 |     0.734 |    0.204 |               34 |
| Decision Tree       | Tuned F0.5  |        0.68 | 90.41%     | 35.70%      | 11.88%   | 0.178 |     0.734 |    0.204 |               34 |
| Random Forest       | Default 0.5 |        0.5  | 88.86%     | 22.38%      | 11.04%   | 0.148 |     0.636 |    0.147 |               34 |
| Random Forest       | Tuned F0.5  |        0.2  | 85.95%     | 21.84%      | 23.46%   | 0.226 |     0.636 |    0.147 |               34 |
| XGBoost             | Default 0.5 |        0.5  | 90.75%     | 38.06%      | 8.99%    | 0.145 |     0.752 |    0.222 |               34 |
| XGBoost             | Tuned F0.5  |        0.26 | 85.27%     | 23.88%      | 31.23%   | 0.271 |     0.752 |    0.222 |               34 |

#### 💡 Conclusion for ICU (Size: 100,000)
The best tuned model was **Decision Tree** (Acc: 90.41%, Prec: 35.70% at T=0.68). LASSO reduced features to 34 and SMOTEENN adjusted training rows from 70006 to 101362.

### Target Task: `INTUBED`

> **Actual Rows Available/Used:** 100,000

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 79.95%     | 32.10%      | 13.24%   | 0.188 |     0.668 |    0.273 |               34 |
| Logistic Regression | Tuned F0.5  |        0.39 | 74.12%     | 29.47%      | 34.58%   | 0.318 |     0.668 |    0.273 |               34 |
| Decision Tree       | Default 0.5 |        0.5  | 81.03%     | 32.40%      | 7.94%    | 0.128 |     0.655 |    0.261 |               34 |
| Decision Tree       | Tuned F0.5  |        0.44 | 77.73%     | 32.02%      | 24.47%   | 0.277 |     0.655 |    0.261 |               34 |
| Random Forest       | Default 0.5 |        0.5  | 79.85%     | 26.71%      | 8.82%    | 0.133 |     0.579 |    0.219 |               34 |
| Random Forest       | Tuned F0.5  |        0.1  | 72.00%     | 25.63%      | 31.72%   | 0.284 |     0.579 |    0.219 |               34 |
| XGBoost             | Default 0.5 |        0.5  | 82.37%     | 35.63%      | 1.18%    | 0.023 |     0.672 |    0.28  |               34 |
| XGBoost             | Tuned F0.5  |        0.18 | 74.23%     | 29.93%      | 35.42%   | 0.324 |     0.672 |    0.28  |               34 |

#### 💡 Conclusion for INTUBED (Size: 100,000)
The best tuned model was **Decision Tree** (Acc: 77.73%, Prec: 32.02% at T=0.44). LASSO reduced features to 34 and SMOTEENN adjusted training rows from 70006 to 80307.

### Target Task: `DEATH`

> **Actual Rows Available/Used:** 100,000

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 89.83%     | 40.56%      | 82.92%   | 0.545 |     0.938 |    0.576 |               31 |
| Logistic Regression | Tuned F0.5  |        0.9  | 93.59%     | 57.45%      | 48.68%   | 0.527 |     0.938 |    0.576 |               31 |
| Decision Tree       | Default 0.5 |        0.5  | 89.98%     | 40.36%      | 76.39%   | 0.528 |     0.898 |    0.497 |               31 |
| Decision Tree       | Tuned F0.5  |        0.89 | 93.45%     | 56.37%      | 47.41%   | 0.515 |     0.898 |    0.497 |               31 |
| Random Forest       | Default 0.5 |        0.5  | 92.85%     | 51.46%      | 46.41%   | 0.488 |     0.894 |    0.458 |               31 |
| Random Forest       | Tuned F0.5  |        0.41 | 92.68%     | 50.13%      | 51.32%   | 0.507 |     0.894 |    0.458 |               31 |
| XGBoost             | Default 0.5 |        0.5  | 93.15%     | 53.03%      | 58.04%   | 0.554 |     0.936 |    0.569 |               31 |
| XGBoost             | Tuned F0.5  |        0.6  | 93.55%     | 56.77%      | 50.68%   | 0.536 |     0.936 |    0.569 |               31 |

#### 💡 Conclusion for DEATH (Size: 100,000)
The best tuned model was **Logistic Regression** (Acc: 93.59%, Prec: 57.45% at T=0.90). LASSO reduced features to 31 and SMOTEENN adjusted training rows from 70006 to 117225.

---

## 🔹 Dataset Size: 500,000

### Target Task: `ICU`

> **Actual Rows Available/Used:** 192,543

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 81.74%     | 21.12%      | 39.70%   | 0.276 |     0.752 |    0.223 |               33 |
| Logistic Regression | Tuned F0.5  |        0.61 | 88.66%     | 28.81%      | 20.09%   | 0.237 |     0.752 |    0.223 |               33 |
| Decision Tree       | Default 0.5 |        0.5  | 84.66%     | 22.85%      | 31.63%   | 0.265 |     0.737 |    0.22  |               33 |
| Decision Tree       | Tuned F0.5  |        0.6  | 90.10%     | 34.70%      | 14.75%   | 0.207 |     0.737 |    0.22  |               33 |
| Random Forest       | Default 0.5 |        0.5  | 89.31%     | 24.12%      | 10.28%   | 0.144 |     0.626 |    0.146 |               33 |
| Random Forest       | Tuned F0.5  |        0.3  | 88.04%     | 22.92%      | 15.46%   | 0.185 |     0.626 |    0.146 |               33 |
| XGBoost             | Default 0.5 |        0.5  | 90.92%     | 41.18%      | 8.58%    | 0.142 |     0.757 |    0.234 |               33 |
| XGBoost             | Tuned F0.5  |        0.36 | 89.49%     | 30.89%      | 16.17%   | 0.212 |     0.757 |    0.234 |               33 |

#### 💡 Conclusion for ICU (Size: 500,000)
The best tuned model was **Decision Tree** (Acc: 90.10%, Prec: 34.70% at T=0.60). LASSO reduced features to 33 and SMOTEENN adjusted training rows from 134791 to 187707.

### Target Task: `INTUBED`

> **Actual Rows Available/Used:** 192,706

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 80.90%     | 32.34%      | 8.56%    | 0.135 |     0.65  |    0.261 |               34 |
| Logistic Regression | Tuned F0.5  |        0.34 | 72.92%     | 27.98%      | 35.00%   | 0.311 |     0.65  |    0.261 |               34 |
| Decision Tree       | Default 0.5 |        0.5  | 82.29%     | 34.08%      | 1.51%    | 0.029 |     0.653 |    0.259 |               34 |
| Decision Tree       | Tuned F0.5  |        0.34 | 73.83%     | 28.78%      | 33.82%   | 0.311 |     0.653 |    0.259 |               34 |
| Random Forest       | Default 0.5 |        0.5  | 80.60%     | 30.18%      | 8.46%    | 0.132 |     0.555 |    0.209 |               34 |
| Random Forest       | Tuned F0.5  |        0.1  | 73.83%     | 24.41%      | 23.77%   | 0.241 |     0.555 |    0.209 |               34 |
| XGBoost             | Default 0.5 |        0.5  | 82.53%     | 49.68%      | 1.55%    | 0.03  |     0.66  |    0.27  |               34 |
| XGBoost             | Tuned F0.5  |        0.14 | 71.39%     | 27.53%      | 39.10%   | 0.323 |     0.66  |    0.27  |               34 |

#### 💡 Conclusion for INTUBED (Size: 500,000)
The best tuned model was **Random Forest** (Acc: 73.83%, Prec: 24.41% at T=0.10). LASSO reduced features to 34 and SMOTEENN adjusted training rows from 134905 to 148544.

### Target Task: `DEATH`

> **Actual Rows Available/Used:** 500,000

| Model               | Tuning      |   Threshold | Accuracy   | Precision   | Recall   |    F1 |   ROC-AUC |   PR-AUC |   LASSO_Features |
|:--------------------|:------------|------------:|:-----------|:------------|:---------|------:|----------:|---------:|-----------------:|
| Logistic Regression | Default 0.5 |        0.5  | 90.33%     | 41.79%      | 80.77%   | 0.551 |     0.937 |    0.55  |               33 |
| Logistic Regression | Tuned F0.5  |        0.87 | 93.46%     | 56.43%      | 47.74%   | 0.517 |     0.937 |    0.55  |               33 |
| Decision Tree       | Default 0.5 |        0.5  | 90.62%     | 42.32%      | 76.65%   | 0.545 |     0.928 |    0.527 |               33 |
| Decision Tree       | Tuned F0.5  |        0.88 | 93.55%     | 57.75%      | 44.83%   | 0.505 |     0.928 |    0.527 |               33 |
| Random Forest       | Default 0.5 |        0.5  | 92.73%     | 50.67%      | 34.13%   | 0.408 |     0.833 |    0.393 |               33 |
| Random Forest       | Tuned F0.5  |        0.32 | 92.37%     | 47.85%      | 43.81%   | 0.457 |     0.833 |    0.393 |               33 |
| XGBoost             | Default 0.5 |        0.5  | 93.33%     | 54.28%      | 57.91%   | 0.56  |     0.939 |    0.576 |               33 |
| XGBoost             | Tuned F0.5  |        0.6  | 93.56%     | 56.98%      | 50.06%   | 0.533 |     0.939 |    0.576 |               33 |

#### 💡 Conclusion for DEATH (Size: 500,000)
The best tuned model was **XGBoost** (Acc: 93.56%, Prec: 56.98% at T=0.60). LASSO reduced features to 33 and SMOTEENN adjusted training rows from 350030 to 537300.

---

