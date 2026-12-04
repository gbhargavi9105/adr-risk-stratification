"""Shared settings. Change USE_COUNTRY, then re-run train.py (and explain.py / the app).

True  -> country is used as a feature (it acts partly as a reporting-pattern shortcut)
False -> country is removed (recommended final model)
"""
USE_COUNTRY = False

NUM = ["age_years", "wt_kg", "n_drugs", "n_reactions"]
CAT = ["sex", "occp_cod", "ps_drug", "route"] + (["country"] if USE_COUNTRY else [])
TAG = "with_country" if USE_COUNTRY else "no_country"
