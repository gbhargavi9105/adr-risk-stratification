# Personalized ADR Risk Stratification using Explainable ML

Estimates the risk of a **severe outcome** among reported adverse drug
reactions (ADRs) using FDA FAERS 2026 Q1 data. Models are explained
with SHAP and served through a Streamlit app.

> Educational project. Not a medical diagnosis or prescribing tool.

## What it does
- Builds a 397,209-report modelling table from FAERS (DEMO, DRUG, REAC, OUTC)
- Compares Logistic Regression, Random Forest and XGBoost
- Explains predictions globally and per patient with SHAP
- Removes the reporting-country feature after finding it was a
  reporting artifact (US 16.5% vs non-US 46.7% severe)

## Results (test set, final model without country)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.659 | 0.440 | 0.757 | 0.557 | 0.764 |
| Random Forest | 0.693 | 0.474 | 0.778 | 0.589 | 0.799 |
| XGBoost | 0.690 | 0.470 | 0.771 | 0.584 | 0.792 |

## Project structure
src/ (data build, training, SHAP) · app/ (Streamlit) ·
notebooks/ (EDA) · reports/ (metrics and figures)

## Run it
'''
pip install -r requirements.txt
python src/build_dataset.py
python src/train.py
python src/explain.py
streamlit run app/app.py
'''

Download the FAERS ASCII files from the FDA website into data/raw/.
The Random Forest model file is over 100 MB, so it is not stored here;
train.py regenerates it.

## Limitations
FAERS is a voluntary reporting system with under-reporting and missing
data. The output is a relative risk score, not a calibrated probability.

## Authors
Gusiri Bhargavi and Agnibala Sahu, Shri Shankaracharya Technical Campus,
Bhilai. Guide: Dr. Avinash Dhole.
