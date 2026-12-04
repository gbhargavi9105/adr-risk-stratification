"""Build one model-ready table from a FAERS quarter (ASCII files, '$' delimited)."""
import os, sys
import numpy as np
import pandas as pd

RAW = "data/raw"
OUT = "data/processed/adr_model_table.parquet"
SEVERE = {"DE", "LT", "HO", "DS", "CA", "RI"}   # OT (other serious) is NOT counted as severe
TOP_DRUGS, TOP_COUNTRIES = 40, 10


def read_table(prefix):
    """Find DEMOxxQx.txt / DRUGxxQx.txt ... anywhere under data/raw (any case) and read all quarters."""
    frames = []
    for root, _, files in os.walk(RAW):
        for f in files:
            if f.lower().startswith(prefix.lower()) and f.lower().endswith(".txt"):
                df = pd.read_csv(os.path.join(root, f), sep="$", dtype=str, quoting=3,
                                 encoding="latin-1", on_bad_lines="skip", low_memory=False)
                df.columns = [c.strip().lower() for c in df.columns]
                frames.append(df)
    if not frames:
        sys.exit(f"No {prefix}*.txt found under {RAW}")
    return pd.concat(frames, ignore_index=True)


def main():
    demo, drug = read_table("DEMO"), read_table("DRUG")
    reac, outc = read_table("REAC"), read_table("OUTC")
    print("raw demo rows:", len(demo))

    # 1) keep only the latest version of every case
    demo["caseversion"] = pd.to_numeric(demo["caseversion"], errors="coerce").fillna(0)
    demo = (demo.sort_values(["caseid", "caseversion"])
                .drop_duplicates("caseid", keep="last"))
    print("after keeping latest case version:", len(demo))

    # 2) units -> years and kg
    age_f = {"YR": 1, "DEC": 10, "MON": 1 / 12, "WK": 1 / 52.18, "DY": 1 / 365.25, "HR": 1 / 8766}
    demo["age_years"] = pd.to_numeric(demo["age"], errors="coerce") * demo["age_cod"].map(age_f)
    demo.loc[~demo["age_years"].between(0, 110), "age_years"] = np.nan
    wt_f = {"KG": 1, "LBS": 0.4536, "GMS": 0.001}
    demo["wt_kg"] = pd.to_numeric(demo["wt"], errors="coerce") * demo["wt_cod"].map(wt_f)
    demo.loc[~demo["wt_kg"].between(2, 300), "wt_kg"] = np.nan
    demo["sex"] = demo["sex"].where(demo["sex"].isin(["M", "F"]))          # UNK -> missing
    country_col = "occr_country" if "occr_country" in demo else "reporter_country"
    top_c = demo[country_col].value_counts().head(TOP_COUNTRIES).index
    demo["country"] = demo[country_col].where(demo[country_col].isin(top_c), "OTHER")

    # 3) drug features
    drug["drugname"] = drug["drugname"].str.upper().str.strip()
    if "prod_ai" in drug:
        drug["drugname"] = drug["prod_ai"].str.upper().str.strip().fillna(drug["drugname"])
    n_drugs = drug.groupby("primaryid").size().rename("n_drugs")
    ps = drug[drug["role_cod"] == "PS"].drop_duplicates("primaryid")[["primaryid", "drugname", "route"]]
    ps = ps.rename(columns={"drugname": "ps_drug"})
    top_d = ps["ps_drug"].value_counts().head(TOP_DRUGS).index
    ps["ps_drug"] = ps["ps_drug"].where(ps["ps_drug"].isin(top_d), "OTHER")
    ps["route"] = ps["route"].str.upper().fillna("UNK")

    # 4) reaction count only (NOT the reaction names -> they would leak the outcome)
    n_reac = reac.groupby("primaryid").size().rename("n_reactions")

    # 5) label from the documented outcome codes
    severe_ids = set(outc.loc[outc["outc_cod"].isin(SEVERE), "primaryid"])

    df = (demo[["primaryid", "age_years", "wt_kg", "sex", "country", "occp_cod"]]
          .merge(ps, on="primaryid", how="inner")
          .merge(n_drugs, on="primaryid", how="left")
          .merge(n_reac, on="primaryid", how="left"))
    df["severe"] = df["primaryid"].isin(severe_ids).astype(int)
    df["occp_cod"] = df["occp_cod"].fillna("UNK")
    df = df.drop(columns="primaryid")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_parquet(OUT, index=False)
    print("saved", OUT, df.shape)
    print(df["severe"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
