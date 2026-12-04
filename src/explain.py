"""Global + local SHAP explanations for a tree model pipeline."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

pipe = joblib.load("models/xgb_pipeline.joblib")      # tree-based -> TreeExplainer works
pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
X_te = pd.read_parquet("data/processed/X_test.parquet").sample(2000, random_state=0)
Xt = pd.DataFrame(pre.transform(X_te), columns=pre.get_feature_names_out())

explainer = shap.TreeExplainer(clf)
sv = explainer(Xt)                                      # sv.values: (n_samples, n_features)

shap.summary_plot(sv.values, Xt, show=False, max_display=15)        # GLOBAL (beeswarm)
plt.tight_layout(); plt.savefig("reports/figures/shap_summary.png", dpi=150); plt.close()
shap.summary_plot(sv.values, Xt, plot_type="bar", show=False, max_display=15)
plt.tight_layout(); plt.savefig("reports/figures/shap_bar.png", dpi=150); plt.close()

shap.plots.waterfall(sv[0], show=False)                              # LOCAL (one patient)
plt.tight_layout(); plt.savefig("reports/figures/shap_patient0.png", dpi=150); plt.close()
print("saved SHAP figures")
