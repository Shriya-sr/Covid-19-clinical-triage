# 🧪 Results: Sampling Strategy & Threshold-Tuning Experiments

## 📋 Overview
This batch compares **six imbalance-handling strategies** (class weighting, no weighting, three undersampling ratios, one oversampling ratio) for **Random Forest** and **XGBoost** on the three triage tasks: **ICU admission**, **mechanical ventilation (intubed)** and **death**. For every setting we report the default `0.5` cutoff and a **validation-tuned cutoff** that targets **recall ≥ 0.85**, because for triage, missing a severe case is costlier than a false alarm.

The question this run answers: *does changing the sampling strategy improve the model, or does the decision threshold matter more?*

## 🏗️ Architecture Details

| Component | Configuration |
|-----------|---------------|
| **Dataset** | `Covid Data.csv` (clinical and demographic features only; no CT/radiomics) |
| **Features** | sex, age, pregnant, diabetes, copd, asthma, inmsupr, hipertension, other_disease, cardiovascular, obesity, renal_chronic, tobacco, pneumonia, classification_final, usmer, medical_unit |
| **Task scope** | ICU and Intubed: hospitalized patients only (`patient_type == 2`). Death: all patients (stratified subsample of 300,000 rows for speed) |
| **Splits** | Stratified `60%` Train, `20%` Validation, `20%` Test |
| **Models** | Random Forest (100 trees, `min_samples_leaf=5`), XGBoost (200 trees, `max_depth=5`, `learning_rate=0.1`). Identical hyperparameters across all strategies |
| **Resampling** | Applied only to the Training set, inside an `imblearn` Pipeline (no leakage into validation or test) |
| **Threshold tuning** | On the Validation set: highest-precision cutoff that still reaches **recall ≥ 0.85**. The Test set is never used to choose it |
| **Metrics** | Accuracy, Balanced Accuracy, Precision, Recall, F1, MCC, ROC-AUC, PR-AUC |

### Strategies compared

| Strategy | What it does |
|----------|--------------|
| **class_weight (current)** | No rows changed. Errors on the rare class are penalized more (`class_weight='balanced'` for RF, `scale_pos_weight=neg/pos` for XGBoost) |
| **no weighting** | Raw class imbalance, nothing applied |
| **undersample 0.3 / 0.5 / 1.0** | Randomly removes majority-class training rows until rare:common ratio is 0.3 / 0.5 / 1.0 (1.0 = balanced) |
| **oversample 0.5** | Randomly duplicates rare-class training rows until rare:common ratio is 0.5 |

### Majority-class baseline

Accuracy of a model that predicts "no" for every patient. Any accuracy should be read against this number.

| Task | Positive rate (approx.) | Baseline accuracy (approx.) |
|:---|---:|---:|
| ICU | 8.8% | 91.2% |
| INTUBED | 17.5% | 82.5% |
| DEATH | 7.3% | 92.7% |

*Derived from the `no weighting @0.5` rows of the result CSVs, so values are approximate.*

---

# 📊 Detailed Results by Task (tuned threshold, recall target ≥ 0.85)

## 🔹 Target Task: `ICU`

| Model | Strategy | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | class_weight (current) | 0.345 | 58.74% | 15.88% | 86.36% | 0.268 | 0.785 | 0.274 |
| XGBoost | no weighting | 0.053 | 59.59% | 16.10% | 85.82% | 0.271 | 0.786 | 0.273 |
| XGBoost | oversample 0.5 | 0.218 | 59.11% | 15.96% | 86.00% | 0.269 | 0.784 | 0.272 |
| XGBoost | undersample 0.3 | 0.147 | 59.35% | 16.00% | 85.74% | 0.270 | 0.785 | 0.270 |
| XGBoost | undersample 0.5 | 0.226 | 59.40% | 16.02% | 85.74% | 0.270 | 0.785 | 0.269 |
| XGBoost | undersample 1.0 | 0.373 | 59.11% | 15.95% | 85.97% | 0.269 | 0.782 | 0.256 |
| Random Forest | undersample 0.5 | 0.250 | 59.38% | 15.98% | 85.47% | 0.269 | 0.783 | 0.270 |
| Random Forest | no weighting | 0.060 | 58.65% | 15.69% | 85.08% | 0.265 | 0.776 | 0.267 |
| Random Forest | undersample 0.3 | 0.165 | 59.31% | 15.97% | 85.56% | 0.269 | 0.781 | 0.265 |
| Random Forest | class_weight (current) | 0.304 | 58.10% | 15.57% | 85.56% | 0.263 | 0.774 | 0.259 |
| Random Forest | undersample 1.0 | 0.402 | 59.79% | 16.10% | 85.32% | 0.271 | 0.781 | 0.258 |
| Random Forest | oversample 0.5 | 0.197 | 57.22% | 15.23% | 85.08% | 0.258 | 0.768 | 0.250 |

#### 💡 Conclusion for ICU
- Across all 12 model/strategy combinations, ROC-AUC only ranges from **0.768 to 0.786** and PR-AUC from **0.250 to 0.274**, so the sampling strategy barely changes how well patients are ranked.
- At the tuned threshold, accuracy lies in **57.2% to 59.8%** and recall in **85.1% to 86.4%** for every strategy, so the strategies end up at nearly the same operating point.
- Highest PR-AUC: **XGBoost / class_weight (current)** (threshold 0.345): accuracy 58.74%, precision 15.88%, recall 86.36%.
- With no weighting at the default 0.5 cutoff, XGBoost reaches 91.3% accuracy but only **3.1% recall**: it labels almost everyone negative, which is why accuracy alone is misleading here.
- Tuned accuracy is **below** the 91.2% majority baseline. This is the cost of catching about 85% of severe cases; Balanced Accuracy and MCC are the fairer summaries.

---

## 🔹 Target Task: `INTUBED`

| Model | Strategy | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | no weighting | 0.140 | 49.67% | 23.60% | 84.12% | 0.369 | 0.697 | 0.309 |
| XGBoost | class_weight (current) | 0.427 | 49.60% | 23.56% | 84.04% | 0.368 | 0.697 | 0.306 |
| XGBoost | oversample 0.5 | 0.271 | 49.38% | 23.52% | 84.34% | 0.368 | 0.696 | 0.306 |
| XGBoost | undersample 0.3 | 0.184 | 49.57% | 23.52% | 83.84% | 0.367 | 0.696 | 0.306 |
| XGBoost | undersample 0.5 | 0.273 | 49.62% | 23.51% | 83.64% | 0.367 | 0.695 | 0.306 |
| XGBoost | undersample 1.0 | 0.424 | 49.49% | 23.48% | 83.75% | 0.367 | 0.693 | 0.303 |
| Random Forest | no weighting | 0.129 | 47.88% | 23.03% | 84.74% | 0.362 | 0.688 | 0.299 |
| Random Forest | undersample 0.5 | 0.269 | 48.82% | 23.33% | 84.45% | 0.366 | 0.691 | 0.298 |
| Random Forest | undersample 0.3 | 0.180 | 48.57% | 23.25% | 84.49% | 0.365 | 0.690 | 0.298 |
| Random Forest | class_weight (current) | 0.369 | 48.25% | 23.12% | 84.40% | 0.363 | 0.687 | 0.295 |
| Random Forest | undersample 1.0 | 0.422 | 48.76% | 23.30% | 84.40% | 0.365 | 0.691 | 0.294 |
| Random Forest | oversample 0.5 | 0.236 | 47.50% | 22.90% | 84.76% | 0.361 | 0.684 | 0.290 |

#### 💡 Conclusion for INTUBED
- Across all 12 model/strategy combinations, ROC-AUC only ranges from **0.684 to 0.697** and PR-AUC from **0.290 to 0.309**, so the sampling strategy barely changes how well patients are ranked.
- At the tuned threshold, accuracy lies in **47.5% to 49.7%** and recall in **83.6% to 84.8%** for every strategy, so the strategies end up at nearly the same operating point.
- Highest PR-AUC: **XGBoost / no weighting** (threshold 0.140): accuracy 49.67%, precision 23.60%, recall 84.12%.
- With no weighting at the default 0.5 cutoff, XGBoost reaches 82.6% accuracy but only **0.8% recall**: it labels almost everyone negative, which is why accuracy alone is misleading here.
- Tuned accuracy is **below** the 82.5% majority baseline. This is the cost of catching about 85% of severe cases; Balanced Accuracy and MCC are the fairer summaries.

---

## 🔹 Target Task: `DEATH`

| Model | Strategy | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | no weighting | 0.135 | 89.82% | 40.72% | 84.87% | 0.550 | 0.945 | 0.598 |
| XGBoost | class_weight (current) | 0.664 | 89.83% | 40.71% | 84.74% | 0.550 | 0.945 | 0.598 |
| XGBoost | oversample 0.5 | 0.498 | 89.81% | 40.69% | 84.76% | 0.550 | 0.944 | 0.597 |
| XGBoost | undersample 0.3 | 0.373 | 89.76% | 40.55% | 84.85% | 0.549 | 0.945 | 0.592 |
| XGBoost | undersample 0.5 | 0.514 | 89.89% | 40.87% | 84.62% | 0.551 | 0.944 | 0.588 |
| XGBoost | undersample 1.0 | 0.680 | 89.73% | 40.47% | 84.92% | 0.548 | 0.944 | 0.582 |
| Random Forest | no weighting | 0.150 | 89.63% | 40.22% | 84.83% | 0.546 | 0.943 | 0.590 |
| Random Forest | undersample 0.3 | 0.379 | 89.61% | 40.16% | 84.99% | 0.545 | 0.944 | 0.579 |
| Random Forest | undersample 0.5 | 0.490 | 89.59% | 40.10% | 84.90% | 0.545 | 0.943 | 0.575 |
| Random Forest | class_weight (current) | 0.572 | 89.23% | 39.20% | 84.74% | 0.536 | 0.942 | 0.574 |
| Random Forest | oversample 0.5 | 0.437 | 89.43% | 39.67% | 84.53% | 0.540 | 0.942 | 0.570 |
| Random Forest | undersample 1.0 | 0.633 | 89.37% | 39.56% | 84.99% | 0.540 | 0.943 | 0.554 |

#### 💡 Conclusion for DEATH
- Across all 12 model/strategy combinations, ROC-AUC only ranges from **0.942 to 0.945** and PR-AUC from **0.554 to 0.598**, so the sampling strategy barely changes how well patients are ranked.
- At the tuned threshold, accuracy lies in **89.2% to 89.9%** and recall in **84.5% to 85.0%** for every strategy, so the strategies end up at nearly the same operating point.
- Highest PR-AUC: **XGBoost / no weighting** (threshold 0.135): accuracy 89.82%, precision 40.72%, recall 84.87%.
- With no weighting at the default 0.5 cutoff, XGBoost reaches 94.0% accuracy but only **43.8% recall**: it misses more than half of the positive cases, so accuracy alone flatters it.
- Tuned accuracy (89.8%) is below the 92.7% majority baseline because we force recall above 0.85; this is the intended trade-off.

---

# 🔍 Key Findings

1. **Sampling strategy is not the lever.** ROC-AUC and PR-AUC are essentially flat across strategies; resampling or weighting only moves the probability scale.
2. **The decision threshold is the lever.** Accuracy, precision and recall trade off through the cutoff. Models trained on resampled or weighted data need different cutoffs (see the `Threshold` column) to reach the same recall.
3. **Task difficulty differs a lot.** Death is predicted well (ROC-AUC ≈ 0.94), ICU moderately (≈ 0.78) and intubation weakly (≈ 0.69), which is plausible given the dataset lacks vitals, oxygen saturation and lab values.
4. **Simplest sound choice:** XGBoost without weighting, plus a validation-tuned threshold per task, ties or leads on PR-AUC for all three tasks.

# ⚖️ Comparison with the SMOTE + F0.5 Run (`run_2`)

The `run_2` pipeline uses SMOTE and a threshold that maximizes F0.5 (favoring precision). Ours fixes recall at ≥ 0.85. The two use different splits and model settings, so compare the *direction*, not exact values. Figures below are `run_2` at 1,000,000 rows, best model by accuracy, versus our XGBoost (no weighting, tuned).

| Task | Pipeline | Model | Accuracy | Precision | Recall | ROC-AUC (XGBoost) |
|:---|:---|:---|---:|---:|---:|---:|
| ICU | run_2 (SMOTE, F0.5) | Decision Tree | 90.42% | 38.11% | 15.14% | 0.753 |
| ICU | This run (recall ≥ 0.85) | XGBoost | 59.59% | 16.10% | 85.82% | 0.786 |
| INTUBED | run_2 (SMOTE, F0.5) | Logistic Regression | 76.52% | 31.49% | 29.28% | 0.674 |
| INTUBED | This run (recall ≥ 0.85) | XGBoost | 49.67% | 23.60% | 84.12% | 0.697 |
| DEATH | run_2 (SMOTE, F0.5) | XGBoost | 93.71% | 59.40% | 45.32% | 0.938 |
| DEATH | This run (recall ≥ 0.85) | XGBoost | 89.82% | 40.72% | 84.87% | 0.945 |

`run_2` reports higher accuracy and precision, but its ICU and intubation recall is far lower (15% and 29% for the highlighted models), i.e. most severe cases are missed. Our setting catches about 85% of them at the price of more false alarms. Which operating point is right depends on the clinical goal; the report should state the choice explicitly.

---

# 📎 Appendix: Default 0.5 Threshold Results

Shown for transparency. Models trained with different strategies produce differently scaled probabilities, so `0.5` is **not** a like-for-like cutoff across strategies.

### `ICU` @ 0.5

| Model | Strategy | Accuracy | Precision | Recall | F1 | Balanced Acc | MCC |
|:---|:---|---:|---:|---:|---:|---:|---:|
| XGBoost | class_weight (current) | 68.26% | 18.57% | 77.55% | 0.300 | 0.725 | 0.264 |
| XGBoost | no weighting | 91.32% | 57.87% | 3.05% | 0.058 | 0.514 | 0.118 |
| XGBoost | oversample 0.5 | 81.35% | 23.50% | 50.12% | 0.320 | 0.672 | 0.250 |
| XGBoost | undersample 0.3 | 89.93% | 35.92% | 19.19% | 0.250 | 0.580 | 0.213 |
| XGBoost | undersample 0.5 | 80.23% | 22.97% | 53.41% | 0.321 | 0.681 | 0.254 |
| XGBoost | undersample 1.0 | 66.42% | 18.02% | 79.89% | 0.294 | 0.725 | 0.261 |
| Random Forest | class_weight (current) | 74.01% | 20.06% | 65.95% | 0.308 | 0.704 | 0.254 |
| Random Forest | no weighting | 91.32% | 70.67% | 1.57% | 0.031 | 0.508 | 0.097 |
| Random Forest | oversample 0.5 | 83.08% | 23.39% | 40.95% | 0.298 | 0.640 | 0.220 |
| Random Forest | undersample 0.3 | 89.75% | 34.93% | 19.72% | 0.252 | 0.581 | 0.211 |
| Random Forest | undersample 0.5 | 81.59% | 23.66% | 49.53% | 0.320 | 0.671 | 0.250 |
| Random Forest | undersample 1.0 | 66.59% | 18.03% | 79.39% | 0.294 | 0.724 | 0.260 |

### `INTUBED` @ 0.5

| Model | Strategy | Accuracy | Precision | Recall | F1 | Balanced Acc | MCC |
|:---|:---|---:|---:|---:|---:|---:|---:|
| XGBoost | class_weight (current) | 59.85% | 25.89% | 69.74% | 0.378 | 0.637 | 0.209 |
| XGBoost | no weighting | 82.59% | 60.92% | 0.79% | 0.016 | 0.503 | 0.054 |
| XGBoost | oversample 0.5 | 78.68% | 35.28% | 26.43% | 0.302 | 0.581 | 0.182 |
| XGBoost | undersample 0.3 | 82.39% | 43.62% | 2.79% | 0.052 | 0.510 | 0.073 |
| XGBoost | undersample 0.5 | 78.65% | 35.02% | 26.03% | 0.299 | 0.579 | 0.179 |
| XGBoost | undersample 1.0 | 59.46% | 25.82% | 70.51% | 0.378 | 0.638 | 0.210 |
| Random Forest | class_weight (current) | 65.12% | 26.93% | 58.21% | 0.368 | 0.624 | 0.194 |
| Random Forest | no weighting | 82.53% | 48.61% | 1.04% | 0.020 | 0.504 | 0.050 |
| Random Forest | oversample 0.5 | 78.47% | 33.54% | 23.74% | 0.278 | 0.569 | 0.159 |
| Random Forest | undersample 0.3 | 82.14% | 39.76% | 4.35% | 0.078 | 0.515 | 0.082 |
| Random Forest | undersample 0.5 | 78.65% | 34.85% | 25.55% | 0.295 | 0.577 | 0.175 |
| Random Forest | undersample 1.0 | 60.42% | 25.99% | 68.55% | 0.377 | 0.636 | 0.208 |

### `DEATH` @ 0.5

| Model | Strategy | Accuracy | Precision | Recall | F1 | Balanced Acc | MCC |
|:---|:---|---:|---:|---:|---:|---:|---:|
| XGBoost | class_weight (current) | 86.84% | 34.65% | 89.48% | 0.500 | 0.881 | 0.506 |
| XGBoost | no weighting | 93.99% | 63.07% | 43.83% | 0.517 | 0.709 | 0.495 |
| XGBoost | oversample 0.5 | 89.83% | 40.72% | 84.71% | 0.550 | 0.875 | 0.543 |
| XGBoost | undersample 0.3 | 91.62% | 45.85% | 78.08% | 0.578 | 0.854 | 0.558 |
| XGBoost | undersample 0.5 | 89.64% | 40.26% | 85.15% | 0.547 | 0.876 | 0.541 |
| XGBoost | undersample 1.0 | 86.45% | 33.98% | 89.71% | 0.493 | 0.880 | 0.501 |
| Random Forest | class_weight (current) | 87.88% | 36.43% | 87.60% | 0.515 | 0.877 | 0.516 |
| Random Forest | no weighting | 94.06% | 66.60% | 38.13% | 0.485 | 0.683 | 0.476 |
| Random Forest | oversample 0.5 | 90.49% | 42.30% | 81.33% | 0.557 | 0.863 | 0.543 |
| Random Forest | undersample 0.3 | 91.84% | 46.62% | 76.74% | 0.580 | 0.849 | 0.558 |
| Random Forest | undersample 0.5 | 89.79% | 40.59% | 84.40% | 0.548 | 0.873 | 0.541 |
| Random Forest | undersample 1.0 | 86.10% | 33.40% | 89.98% | 0.487 | 0.879 | 0.496 |

---

## ▶️ How to Reproduce

```
pip install xgboost scikit-learn pandas numpy imbalanced-learn
cd src
python run_experiments.py
```
Outputs: `results/metrics/<task>_sampling_experiments.csv`.

## ⚠️ Limitations

- Single train/validation/test split and a single random seed; differences of about 0.01 in AUC between strategies are within noise and should not be over-interpreted.
- The death task uses a stratified 300,000-row subsample for speed.
- Only demographics and comorbidities are available; intubation in particular depends on clinical signals not present in this dataset.
- Results use the recall target 0.85 only; other targets (e.g. 0.70 or 0.90) will shift accuracy and precision.
