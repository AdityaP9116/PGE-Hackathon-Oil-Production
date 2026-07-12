
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, cross_validate, cross_val_predict
from sklearn.base import BaseEstimator, RegressorMixin, clone
import logging
import joblib
import sys
import os

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_STATE = 42

# Add src to path for feature engineering import
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.feature_engineering_ensemble import (
    aggregate_well_features, add_sand_features, add_spatial_knn_features
)

def load_data():
    logger.info("Loading data...")
    # Adjust paths as needed
    data_dir = os.path.join(os.path.dirname(__file__), '..')
    prod_logs = pd.read_csv(os.path.join(data_dir, "Well_log_data_production_wells.csv"))
    pre_logs = pd.read_csv(os.path.join(data_dir, "Well_log_data_preproduction_wells.csv"))
    prod_hist = pd.read_csv(os.path.join(data_dir, "Production_history_production_wells.csv"))
    sand_map = np.load(os.path.join(data_dir, "2d_sand_proportion.npy"))
    return prod_logs, pre_logs, prod_hist, sand_map

def build_target(prod_hist):
    logger.info("Building target variable...")
    prod_hist = prod_hist.copy()
    prod_hist["Date"] = pd.to_datetime(prod_hist["Date"])
    
    START = pd.Timestamp("2022-12-01")
    END = pd.Timestamp("2025-11-01")
    oil_col = "Cumulative Oil Production, BBL"
    
    def cum_at_or_before(df, t):
        d = df[df["Date"] <= t]
        if len(d) == 0: return 0.0
        return float(d.iloc[-1][oil_col])

    ys = []
    for wid, g in prod_hist.sort_values("Date").groupby("Well_ID"):
        start_cum = cum_at_or_before(g, START)
        end_cum = cum_at_or_before(g, END)
        ys.append((wid, max(0.0, end_cum - start_cum)))
        
    return pd.DataFrame(ys, columns=["Well_ID", "y_3yr_cum_oil"])

def get_robust_sand_bounds(prod_logs):
    # Global bounds for robust scaling
    x_min, x_max = prod_logs.X.min(), prod_logs.X.max()
    y_min, y_max = prod_logs.Y.min(), prod_logs.Y.max()
    logger.info(f"Sand Map Robust Bounds: X[{x_min:.2f}, {x_max:.2f}] Y[{y_min:.2f}, {y_max:.2f}]")
    return x_min, x_max, y_min, y_max

def prepare_features(prod_logs, pre_logs, sand_map):
    logger.info("Executing feature engineering...")
    
    # 1. Aggregate Well Features
    X_prod_base = aggregate_well_features(prod_logs)
    X_pre_base = aggregate_well_features(pre_logs)
    
    # 2. Add Sand Map Features (Robust Scaling)
    x_min, x_max, y_min, y_max = get_robust_sand_bounds(prod_logs) # Use training bounds for both
    X_prod_sand = add_sand_features(X_prod_base, sand_map, x_min, x_max, y_min, y_max)
    X_pre_sand = add_sand_features(X_pre_base, sand_map, x_min, x_max, y_min, y_max)
    
    # 3. Add Multi-Scale Spatial kNN Features (k=5, 10, 20, 50)
    X_prod_final, X_pre_final = add_spatial_knn_features(X_prod_sand, X_pre_sand)
    
    return X_prod_final, X_pre_final

def ttr(base_estimator):
    """Target Transform Regressor wrapper (log1p)"""
    return TransformedTargetRegressor(
        regressor=base_estimator,
        func=np.log1p,
        inverse_func=np.expm1
    )

class GroupStackingRegressor(BaseEstimator, RegressorMixin):
    """
    Leak-safe stacking that respects group splits (wells).
    Builds OOF predictions for the meta-learner using GroupKFold on the TRAINING data only.
    """
    def __init__(self, base_estimators, meta_estimator=None, cv=None, groups_series=None, n_jobs=-1):
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator if meta_estimator is not None else RidgeCV(alphas=np.logspace(-3, 3, 10))
        self.cv = cv if cv is not None else GroupKFold(n_splits=5)
        self.groups_series = groups_series
        self.n_jobs = n_jobs

    def _resolve_groups(self, X, groups):
        if groups is not None:
            return groups
        if self.groups_series is None:
            raise ValueError("Need groups. Pass groups=... to fit() OR provide groups_series indexed like X.")
        if not hasattr(X, "index"):
            raise ValueError("X must be a pandas DataFrame with an index to recover groups automatically.")
        # Re-align groups to current X index
        return self.groups_series.loc[X.index].values

    def fit(self, X, y, groups=None, **fit_params):
        groups = self._resolve_groups(X, groups)

        # Clone base estimators
        self.base_estimators_ = [(name, clone(est)) for name, est in self.base_estimators]

        # OOF preds for meta learner
        meta_X = np.zeros((len(y), len(self.base_estimators_)), dtype=float)

        # Fit base estimators and generate OOF predictions
        for j, (name, est) in enumerate(self.base_estimators_):
            # Generate OOF predictions using cross_val_predict
            meta_X[:, j] = cross_val_predict(
                est, X, y,
                cv=self.cv,
                groups=groups,
                n_jobs=self.n_jobs
            )
            # Fit final base model on full data
            est.fit(X, y)

        # Fit meta learner on OOF predictions
        self.meta_estimator_ = clone(self.meta_estimator)
        self.meta_estimator_.fit(meta_X, y)
        return self

    def predict(self, X):
        # Generate predictions from base estimators
        meta_X = np.column_stack([est.predict(X) for _, est in self.base_estimators_])
        # Predict using meta estimator
        return self.meta_estimator_.predict(meta_X)

def main():
    # 1. Load & Prepare
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    X_prod, _ = prepare_features(prod_logs, pre_logs, sand_map)
    y_df = build_target(prod_hist)
    
    logger.info(f"Training Data Shape (Pre-Selection): {X_prod.shape}")
    
    # Merge for Training
    data = X_prod.merge(y_df, on="Well_ID", how="inner")
    
    X = data.drop(columns=["Well_ID", "y_3yr_cum_oil"])
    y = data["y_3yr_cum_oil"].values
    groups = data["Well_ID"].values
    
    # 2. Optimal Feature Selection (Top 50 from Multi-Scale Grid Search)
    logger.info("Performing Top-50 Feature Selection (optimized for multi-scale)...")
    # K=50 was found optimal in multi-scale grid search (RMSE=2.40M baseline)
    
    ranker = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE, n_jobs=-1)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    ranker.fit(X_imp, y)
    importances = pd.Series(ranker.feature_importances_, index=X.columns).sort_values(ascending=False)
    top_k_cols = importances.head(50).index.tolist()
    
    logger.info(f"Selected Top 50 Features: {top_k_cols}")
    X_model = X[top_k_cols].copy()
    
    # Provide groups as series for Stacker
    groups_series = pd.Series(groups, index=X_model.index, name="groups")
    
    # 3. Model Definitions
    
    # Preprocessors
    tree_pre = SimpleImputer(strategy="median")
    lin_pre = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    
    # Base Models for Stack
    lgbm_base = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(lgb.LGBMRegressor(
            n_estimators=2500, learning_rate=0.02, num_leaves=64,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
        )))
    ])
    
    hgbr_base = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(HistGradientBoostingRegressor(random_state=RANDOM_STATE)))
    ])
    
    et_base = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(ExtraTreesRegressor(
            n_estimators=1200, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1
        )))
    ])
    
    # Stacking Model
    stack_estimators = [
        ("LGBM", lgbm_base),
        ("HGBR", hgbr_base),
        ("ET", et_base)
    ]
    
    gkf = GroupKFold(n_splits=5)
    
    stacker = GroupStackingRegressor(
        base_estimators=stack_estimators,
        meta_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=gkf,
        groups_series=groups_series,
        n_jobs=-1 # Parallelize base folds
    )
    
    # Ensemble Candidates (Top Level)
    # 1. STACK (The new powerhouse)
    # 2. XGBoost (The Tuned Champion from previous step)
    # 3. BayesRidge (The Stable Anchor)
    
    ensemble_candidates = {
        "STACK": stacker,
        "XGBoost": Pipeline([
            ("pre", tree_pre),
            ("m", ttr(xgb.XGBRegressor(
                n_estimators=7000, learning_rate=0.01, max_depth=4,
                min_child_weight=10, subsample=0.75, colsample_bytree=0.75,
                reg_lambda=3.0, reg_alpha=0.1,
                objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1
            )))
        ]),
        "BayesRidge": Pipeline([
            ("pre", lin_pre),
            ("m", ttr(BayesianRidge(compute_score=True)))
        ])
    }
    
    # 4. Training & Stability Weighting
    logger.info("Training ensemble candidates and calculating stability weights...")
    
    stats = []
    
    for name, model in ensemble_candidates.items():
        # Note: We use n_jobs=1 for STACK here because it already parallelizes internally
        # and nested parallelism can deadlock.
        n_jobs_cv = 1 if name == "STACK" else -1
        
        cv_scores = cross_validate(
            model, X_model, y,
            cv=gkf, groups=groups,
            scoring="neg_root_mean_squared_error",
            n_jobs=n_jobs_cv
        )
        
        rmses = -cv_scores["test_score"]
        mean_rmse = np.mean(rmses)
        std_rmse = np.std(rmses)
        
        logger.info(f"{name}: Mean RMSE={mean_rmse:.0f}, Std={std_rmse:.0f}")
        stats.append({
            "model": name,
            "rmse_mean": mean_rmse,
            "rmse_std": std_rmse,
            "model_obj": model # Store for final fit
        })
        
    stats_df = pd.DataFrame(stats)
    
    # Calculate Weights: 1 / (Mean + Std) - Inverse-Variance Weighting
    stats_df["inv_score"] = 1.0 / (stats_df["rmse_mean"] + stats_df["rmse_std"])
    stats_df["weight"] = stats_df["inv_score"] / stats_df["inv_score"].sum()
    
    logger.info("\nEnsemble Weights:")
    logger.info(stats_df[["model", "rmse_mean", "weight"]])
    
    # 5. Generate OOF Ensemble Predictions for Verification
    logger.info("Generating OOF Ensemble Predictions...")
    oof_ensemble = np.zeros_like(y, dtype=float)
    
    for _, row in stats_df.iterrows():
        model = ensemble_candidates[row["model"]]
        n_jobs_cv = 1 if row["model"] == "STACK" else -1
        
        pred = cross_val_predict(
            model, X_model, y,
            cv=gkf, groups=groups,
            n_jobs=n_jobs_cv
        )
        oof_ensemble += row["weight"] * pred
        
    final_rmse = np.sqrt(np.mean((y - oof_ensemble)**2))
    logger.info(f"Final Stacked Ensemble RMSE: {final_rmse:.2f}")
    
    # 6. Fit Final Models on Full Data and Save
    logger.info("Retraining final base models on full data...")
    final_models_dict = {}
    for _, row in stats_df.iterrows():
        model = ensemble_candidates[row["model"]]
        model.fit(X_model, y)
        final_models_dict[row["model"]] = model
        
    artifact = {
        "models": final_models_dict,
        "weights": stats_df.set_index("model")["weight"].to_dict(),
        "top_features": top_30_cols
    }
    
    joblib.dump(artifact, "ensemble_stack_model.pkl")
    logger.info("Saved ensemble_stack_model.pkl")

if __name__ == "__main__":
    main()
