# Employee Attrition Prediction — Machine Learning Portfolio

An educational proof of concept for an **HR employee attrition risk screening workflow**, developed using the public synthetic IBM HR Analytics dataset.

**[View the project website](https://GG2028.github.io/employee-attrition-ml/)** *(replace `GG2028` if your GitHub username differs)*

## Project overview

- **Business goal:** support HR review prioritisation, not automated employment decisions.
- **Data:** 1,470 synthetic employee records; 237 positive attrition cases (~16.1%).
- **Methods:** stratified train/test split; preprocessing pipeline; Random Forest and Gradient Boosting comparisons; stratified five-fold cross-validation.
- **Final model:** Gradient Boosting Refinement 1, classification threshold **0.24**.
- **Automation demonstration:** batched predictions and a simulated HR Priority Review Report.

## Primary evaluation — original held-out test set

| Metric | Result |
|---|---:|
| Accuracy | 0.8367 |
| Precision (Attrition = Yes) | 0.4906 |
| Recall (Attrition = Yes) | 0.5532 |
| F1 Score | 0.5200 |
| ROC-AUC | 0.8085 |
| Average Precision | 0.5807 |

The test contained **294 cases**, with **26 TP, 220 TN, 27 FP and 21 FN**. The demonstration flagged **53 of 294** cases for potential HR review.

## Supplementary evaluation — 50:50 oversampled test data

| Metric | Original | Oversampled |
|---|---:|---:|
| Accuracy | 0.8367 | 0.7146 |
| Precision | 0.4906 | 0.8312 |
| Recall | 0.5532 | 0.5385 |
| F1 | 0.5200 | 0.6536 |
| ROC-AUC | 0.8085 | 0.8166 |
| Average Precision | 0.5807 | 0.8369 |

**Important:** Resampling the test data changes class prevalence and observation weights; it does **not** improve the trained model. The original test evaluation is the primary result. The oversampled test is a sensitivity demonstration only.

## Notebook and reproduction

Open [`notebook/Employee_Attrition_Public.ipynb`](notebook/Employee_Attrition_Public.ipynb).

The public notebook is intentionally distributed **without embedded execution outputs** or personal absolute file paths. It expects a locally obtained copy of the public dataset at:

```text
data/HR-Employee-Attrition.csv
```

Download the original dataset from its [public source](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), review its terms, and place it at the relative path above. The dataset itself is **not** included in this repository. Run the notebook from the repository root in a Python environment with the required packages (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `joblib`, `IPython`).

## Responsible use and limitations

The data are synthetic, not records from a real employer. Model performance on any actual organisation's workforce remains unverified. This is a learning prototype, **not an operational HR decision system**. Any deployment requires legal/privacy review, subgroup fairness assessment, access controls, audit logging, monitoring and human oversight.

## Privacy and publication

No student name, student number, local username, personal machine path, actual employee data, exported individual-risk CSV or fitted model binary is included in the public release. Check your course's publication rules before making the repository public.
