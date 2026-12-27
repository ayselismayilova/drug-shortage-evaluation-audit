# Leakage-aware evaluation of drug shortage prediction (FDA and FAMHP)

Code, frozen data snapshots and output tables for the paper "A Leakage Audit of Evaluation Pitfalls in Drug Shortage Prediction on Two Public Regulatory Registers".

Frozen snapshots (2026-12-16) are in `data/`. Do not re-download: the Belgian API returns slightly different data per day.

## Run
Python 3, package versions in `requirements.txt` (`shap` is also needed for `fda_extra` and `famhp_extra`, `matplotlib` for the figures).

    python3 audit.py fda              # FDA: grouped CV, paired bootstrap, protocols A-E
    python3 audit.py fda_extra        # FDA: history features, SHAP, calibration
    python3 audit.py famhp            # FAMHP: random vs grouped CV, text ablation, paired bootstrap
    python3 audit.py famhp_extra      # FAMHP: SHAP and calibration
    python3 audit.py famhp_duration   # FAMHP duration: replication of the published pipeline, protocols A-E
    python3 audit.py famhp_protocols  # FAMHP classification: protocols A-D (E is not defined, see below)
    python3 audit.py famhp_ties       # FAMHP duration: protocol E under different tie orders of identical start dates
    python3 audit.py shap_seeds       # SHAP group shares over five seeds (FDA and FAMHP)
    python3 audit.py second_models    # protocols A-E and text vs structured with logistic regression and random forest
    python3 make_figures.py           # figures/fig1.pdf and figures/fig2.pdf from the tables in out/

Outputs go to `out/` (CSV tables and .log files). Every number in the paper comes from these outputs.

## Notes
- Protocols: A bootstrap then random split; B random split; C split then bootstrap the training part; D grouped by generic name (FDA) or active substance (FAMHP); E chronological 80/20; G grouped by company-level event (duration only).
- Protocol E is not defined for FAMHP classification: every date field is missing for about 60% of negative rows and for no positive row, so ordering by date would depend on the label.
- `famhp_protocols` and `famhp_duration` use different feature sets and hyperparameters (see the docstrings in `audit.py`).
