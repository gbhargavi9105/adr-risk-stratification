# ADR severe-outcome risk (explainable ML)
Educational tool only - not a medical or prescribing system.

1. pip install -r requirements.txt
2. Unzip one FAERS quarter (ASCII) into data/raw/
3. python src/build_dataset.py
4. python src/train.py
5. python src/explain.py
6. streamlit run app/app.py

To test before downloading: python tools/make_fake_data.py (then delete data/raw/ascii before real data).
