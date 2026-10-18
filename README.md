# COVID-19 Clinical Data-Based Patient Triage

**Team:** Shashank Keshava Murthy (PES1UG24CS434), Shriya S R (PES1UG24CS449)  
**Class and Section:** 5 H  
**Problem statement:** Clinical Data-Based Patient Triage for COVID-19 (Mortality, ICU, and Mechanical Ventilation)

## Problem Statement
Predict three severe clinical outcomes for COVID-19 patients upon presentation: **Mortality (Death)**, **ICU Admission**, and **Mechanical Ventilation (Intubation)**. The task adapts the clinical triage framing from reference literature (*"CT-based Patient Triage of COVID-19"*) to tabular clinical records: build an interpretable linear baseline (Logistic Regression) and decision tree, scale to high-performing ensemble classifiers (Random Forest, XGBoost), resolve extreme class imbalance using SMOTE and validation-set threshold optimization ($F_{0.5}$ score), and evaluate against a comparative SMOTEENN + LASSO benchmark. We adapt the paper's triage formulation to tabular health data; we do not claim an exact replication of CT radiomics.

## Key Challenges & Solutions

* **Data Leakage:**
  * *Challenge:* Downstream clinical interventions (e.g., ICU admission) can falsely leak into other outcome predictions.
  * *Solution:* Excluded `date_died`, `icu`, and `intubed` from all feature sets. Restricted ICU and Intubation tasks strictly to **hospitalized patients** (`patient_type = 2`), ensuring models evaluate clinical severity rather than hospitalization status.

* **Severe Class Imbalance:**
  * *Challenge:* Rare positive outcomes (~90% survival vs. ~10% severe) cause standard models to default to majority-class guessing.
  * *Solution:* Applied **SMOTE** oversampling on the 70% training split. Tuned decision thresholds on the 15% validation set using the **$F_{0.5}$ score** to heavily favor precision and suppress hospital false alarms.

* **Scalability & Experiment Tracking:**
  * *Challenge:* Evaluating whether model stability and decision boundaries hold across small prototypes vs. massive populations.
  * *Solution:* Built stratified subsets across 4 scales (**50k, 100k, 500k, and 1M rows**). Every execution automatically archives versioned run directories containing metric tables, ROC/PR curves, and automated Markdown reports.

## Machine Learning Models Used
We evaluate four classification models inside a `scikit-learn` Pipeline with robust imputation and One-Hot Encoding:
- **Logistic Regression**: A robust linear baseline.
- **Decision Tree**: For highly interpretable rule-based extraction.
- **Random Forest**: An ensemble method that provides excellent feature importance tracking.
- **XGBoost**: A powerful gradient-boosting framework known for handling tabular data and capturing complex, non-linear relationships in clinical datasets.

## Setup & How to Run

### 1. Prerequisites
* **Python:** 3.8 to 3.11 recommended
* **Git** installed on your system

---

### 2. Environment Setup

Clone the repository and set up a virtual environment:

```bash
# Clone the repository
git clone https://github.com/Shriya-sr/ML-miniproject-covid-19.git
cd "ML-miniproject-covid-19"

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Windows (Command Prompt):
.venv\Scripts\activate.bat
# On macOS / Linux:
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
pip install imbalanced-learn joblib
```

## Structure
- `src/preprocessing.py`: Data loading, cleaning, and subset scaling.
- `src/modeling.py`: Defines the training pipelines incorporating SMOTE.
- `src/evaluation.py`: Handles validation-set threshold optimization, test-set scoring, and figure generation.
- `src/run_pipeline.py`: The main entry point to execute scaled, versioned runs.
- `results/runs/`: The destination for all generated metrics, charts, and automated markdown reports.
---
## Adaptation & Comparison: SMOTEENN and LASSO Methodology

Following the reference literature, we evaluated a comparative pipeline combining **SMOTEENN** (hybrid over- and under-sampling) and **LASSO** ($L_1$ feature selection) against our Standard SMOTE baseline.

* **SMOTEENN:** Couples SMOTE oversampling ($k=5$) with Edited Nearest Neighbours under-sampling ($k=3$) on the 70% training split to prune ambiguous borderline points.
* **LASSO Selection:** Employs $L_1$-regularized Logistic Regression (`solver='saga'`, $C=1.0$) to select non-zero features before classifier training.
---
### Key Benchmark Findings (500k Cohort)
* **Mortality (DEATH):** Statistically identical discrimination across pipelines (Peak AUROC: **0.937** Standard SMOTE vs. **0.939** SMOTEENN + LASSO with XGBoost).
* **ICU & Intubation:** Standard SMOTE outperformed the complex hybrid across operational metrics:
  * **ICU Admission:** AUROC 0.758 vs. 0.757; Precision **38.1%** vs. 34.7%.
  * **Intubation:** AUROC **0.677** vs. 0.660; Precision **30.3%** vs. 28.8%.
> **Takeaway:** While SMOTEENN and LASSO are effective for high-dimensional domains (e.g., CT radiomics), aggressive ENN sample pruning and LASSO sparsity constraints discard subtle boundary signals in compact 17-feature tabular data. Furthermore, ENN's $\mathcal{O}(N^2)$ distance scaling makes Standard SMOTE substantially faster and more computationally scalable without loss in diagnostic accuracy.

### SMOTEENN & LASSO Code Structure
- `src/smotteen&lassocode/run_smoteenn_lasso_sizes.py`: Pipeline running SMOTEENN + LASSO across 50k, 100k, and 500k subsets.
- `src/smotteen&lassocode/generate_smoteenn_report.py`: Aggregates metrics and generates the SMOTEENN summary report.
- `src/smotteen&lassocode/generate_comparison.py`: Compares Standard SMOTE against SMOTEENN + LASSO across matched sample sizes.
- `src/smotteen&lassocode/profile_smoteenn.py`: Profiling script measuring execution times across pipeline stages.
- `results/smoteennresults.md`: Complete performance breakdown of the SMOTEENN + LASSO runs.
- `results/comparison.md`: Head-to-head comparison and clinical analysis between Standard SMOTE and SMOTEENN + LASSO.
