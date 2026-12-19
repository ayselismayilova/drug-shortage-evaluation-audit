# Leakage-aware evaluation of drug shortage classification (FDA and FAMHP)

Frozen snapshots (2026-12-16) are in data/. Do not re-download: the Belgian API returns slightly different data per day.

Run (Python 3, versions in requirements.txt; also needs shap for fda_extra):
    python3 audit.py fda          # grouped CV, paired bootstrap, protocols A-E
    python3 audit.py fda_extra    # history features, SHAP, calibration
    python3 audit.py famhp        # random vs grouped CV, text ablation, paired bootstrap
    python3 audit.py famhp_extra  # SHAP and calibration (Belgium)
    python3 audit.py famhp_duration  # replication of the duration-regression pipeline, protocols A-E

Outputs go to out/ (CSV tables and .log files). Paper numbers must come only from these outputs.
Not yet implemented: figures.
