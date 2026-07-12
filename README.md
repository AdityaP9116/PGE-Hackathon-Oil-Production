# PGE Hackathon — Oil Production Forecasting

Machine learning workflow built for the **Energy A.I. Hackathon 2026** (Hildebrand Department of Petroleum and Geosystems Engineering, UT Austin). The task: predict 3-year cumulative oil production — with uncertainty — for 12 preproduction wells, using well logs, production history, and seismic-derived sand maps from 71 previously producing wells.

## Result

**~1.95M BBL RMSE** (R² > 0.90) using a hierarchical 5-model ensemble.

```
FINAL ENSEMBLE (Weighted Average)
├── STACK (36.6%)       — LightGBM + HistGradientBoosting + ExtraTrees, RidgeCV meta-learner
├── XGBoost (31.1%)     — 7000 estimators, deep regularization
└── BayesianRidge (32.2%) — linear baseline w/ uncertainty quantification
```

Full architecture, hyperparameters, and rationale are in [`docs/FINAL_MODEL_DOCUMENTATION.md`](docs/FINAL_MODEL_DOCUMENTATION.md).

## Approach

- **Feature engineering**: physics-based logs (Vp/Vs, Poisson's ratio, brittleness proxies), multi-scale spatial aggregation (kNN at k=5/10/20/50), sand-map integration, reduced from 145+ engineered features to a top-50 selection via XGBoost importance.
- **Validation**: 5-fold GroupKFold cross-validation grouped by well, preventing leakage across depth samples from the same well.
- **Uncertainty**: bootstrap resampling (100 realizations) centered on the ensemble point estimate.

## Repo structure

```
notebooks/   JARVIS_FINAL.ipynb — end-to-end workflow (data → features → model → predictions)
src/         Modular pipeline code (data loading, feature engineering, training, tuning, evaluation)
data/        Well logs, production history, sand-proportion map, data dictionary
results/     Predictions, solution table, hyperparameters, evaluation figures
docs/        Full model architecture writeup
```

**Note on the trained model artifact**: no `.pkl` is checked in. The checkpoints saved during experimentation (`ensemble_stack_model*.pkl`) predate the final feature-selection step — they were trained on the top 30 features, while the architecture presented (and reproduced in `notebooks/JARVIS_FINAL.ipynb`) uses the top 50. Rather than ship a checkpoint that doesn't quite match the documented architectu