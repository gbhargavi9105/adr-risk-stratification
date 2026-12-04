"""Train Logistic Regression, Random Forest, XGBoost; compare; save the best pipeline."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import NUM, CAT, TAG
print("Running with features:", NUM + CAT)

df = pd.read_parquet("data/processed/adr_model_table.parquet")
X, y = df[NUM + CAT], df["severe"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def make_pre():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="UNK")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
    ])

pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            class_weight="balanced", n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                             scale_pos_weight=pos_weight, eval_metric="logloss",
                             tree_method="hist", n_jobs=-1, random_state=42),
}

rows, fitted = [], {}
fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
for name, clf in models.items():
    pipe = Pipeline([("pre", make_pre()), ("clf", clf)]).fit(X_tr, y_tr)
    pred, prob = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
    rows.append({"model": name, "accuracy": accuracy_score(y_te, pred),
                 "precision": precision_score(y_te, pred), "recall": recall_score(y_te, pred),
                 "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, prob)})
    fitted[name] = pipe
    RocCurveDisplay.from_predictions(y_te, prob, name=name, ax=ax_roc)
    ConfusionMatrixDisplay.from_predictions(y_te, pred, values_format="d")
    plt.title(name); plt.savefig(f"reports/figures/cm_{TAG}_{name.replace(' ', '_')}.png", dpi=150); plt.close()

ax_roc.plot([0, 1], [0, 1], "k--"); ax_roc.set_title("ROC curves (test set)")
fig_roc.savefig(f"reports/figures/roc_{TAG}.png", dpi=150)

res = pd.DataFrame(rows).set_index("model").round(3)
print(res)
res.to_csv(f"reports/model_comparison_{TAG}.csv")

best = res["roc_auc"].idxmax()          # choose by ROC-AUC (or F1 / recall - justify in your report)
print("Best model:", best)
joblib.dump(fitted[best], "models/best_pipeline.joblib")
joblib.dump(fitted["XGBoost"], "models/xgb_pipeline.joblib")   # tree model kept for SHAP
X_te.to_parquet("data/processed/X_test.parquet")
