"""
Thorough GridSearchCV Hyperparameter Tuning for Stacking Models
Tunes: LightGBM and HistGradientBoostingRegressor
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV
import xgboost as xgb
import logging
import sys
import os

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_STATE = 42

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.feature_engineering_ensemble import (
    aggregate_well_features, add_sand_features, add_spatial_knn_features
)

def load_data():
    logger.info("Loading data...")
    data_dir = os.path.join(os.path.dirname(__file__), '..')
    prod_logs = pd.read_csv(os.path.join(data_dir, "Well_log_data_production_wells.csv"))
    pre_logs = pd.read_csv(os.path.join(data_dir, "Well_log_data_preproduction_wells.csv"))
    prod_hist = pd.read_csv(os.path.join(data_dir, "Production_history_production_wells.csv"))
    sand_map = np.load(os.path.join(data_dir, "2d_sand_proportion.npy"))
    return prod_logs, pre_logs, prod_hist, sand_map

def build_target(prod_hist):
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
    x_min, x_max = prod_logs.X.min(), prod_logs.X.max()
    y_min, y_max = prod_logs.Y.min(), prod_logs.Y.max()
    return x_min, x_max, y_min, y_max

def prepare_features(prod_logs, pre_logs, sand_map):
    X_prod_base = aggregate_well_features(prod_logs)
    X_pre_base = aggregate_well_features(pre_logs)
    x_min, x_max, y_min, y_max = get_robust_sand_bounds(prod_logs)
    X_prod_sand = add_sand_features(X_prod_base, sand_map, x_min, x_max, y_min, y_max)
    X_pre_sand = add_sand_features(X_pre_base, sand_map, x_min, x_max, y_min, y_max)
    X_prod_final, X_pre_final = add_spatial_knn_features(X_prod_sand, X_pre_sand, k_neighbors=5)
    return X_prod_final, X_pre_final

def get_top_k_features(X, y, k=30):
    """Select top K features using XGBoost feature importance."""
    ranker = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, 
                               random_state=RANDOM_STATE, n_jobs=-1)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    ranker.fit(X_imp, y)
    importances = pd.Series(ranker.feature_importances_, index=X.columns).sort_values(ascending=False)
    return importances.head(k).index.tolist()

def ttr(base_estimator):
    """Target Transform Regressor wrapper (log1p)"""
    return TransformedTargetRegressor(
        regressor=base_estimator,
        func=np.log1p,
        inverse_func=np.expm1
    )

def tune_lightgbm(X, y, groups):
    """Thorough GridSearchCV for LightGBM."""
    logger.info("\n" + "="*60)
    logger.info("TUNING LIGHTGBM (GRID SEARCH)")
    logger.info("="*60)
    
    pipeline = Pipeline([
        ("pre", SimpleImputer(strategy="median")),
        ("m", lgb.LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1))
    ])
    
    model = ttr(pipeline)
    
    # Thorough Grid
    param_grid = {
        "regressor__m__n_estimators": [2000, 3000, 4000],
        "regressor__m__learning_rate": [0.01, 0.02, 0.03],
        "regressor__m__num_leaves": [31, 48, 64],
        "regressor__m__reg_lambda": [0.5, 1.0, 2.0],
        "regressor__m__subsample": [0.7, 0.8],
        "regressor__m__colsample_bytree": [0.7, 0.8]
    }
    
    total_combinations = 1
    for v in param_grid.values():
        total_combinations *= len(v)
    logger.info(f"Total parameter combinations: {total_combinations}")
    
    gkf = GroupKFold(n_splits=5)
    
    search = GridSearchCV(
        model,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=gkf,
        verbose=2,
        n_jobs=-1
    )
    
    search.fit(X, y, groups=groups)
    
    logger.info(f"\nBest LightGBM RMSE: {-search.best_score_:,.0f}")
    logger.info(f"Best LightGBM Params: {search.best_params_}")
    
    return search.best_params_, -search.best_score_

def tune_hgbr(X, y, groups):
    """Thorough GridSearchCV for HistGradientBoostingRegressor."""
    logger.info("\n" + "="*60)
    logger.info("TUNING HISTGRADIENTBOOSTING (GRID SEARCH)")
    logger.info("="*60)
    
    pipeline = Pipeline([
        ("pre", SimpleImputer(strategy="median")),
        ("m", HistGradientBoostingRegressor(random_state=RANDOM_STATE))
    ])
    
    model = ttr(pipeline)
    
    # Thorough Grid
    param_grid = {
        "regressor__m__max_iter": [200, 500, 1000],
        "regressor__m__learning_rate": [0.02, 0.05, 0.1],
        "regressor__m__max_depth": [4, 6, 8, None],
        "regressor__m__l2_regularization": [0.0, 0.5, 1.0],
        "regressor__m__min_samples_leaf": [10, 20, 30]
    }
    
    total_combinations = 1
    for v in param_grid.values():
        total_combinations *= len(v)
    logger.info(f"Total parameter combinations: {total_combinations}")
    
    gkf = GroupKFold(n_splits=5)
    
    search = GridSearchCV(
        model,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=gkf,
        verbose=2,
        n_jobs=-1
    )
    
    search.fit(X, y, groups=groups)
    
    logger.info(f"\nBest HGBR RMSE: {-search.best_score_:,.0f}")
    logger.info(f"Best HGBR Params: {search.best_params_}")
    
    return search.best_params_, -search.best_score_

def main():
    # 1. Load & Prepare
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    X_prod, _ = prepare_features(prod_logs, pre_logs, sand_map)
    y_df = build_target(prod_hist)
    
    data = X_prod.merge(y_df, on="Well_ID", how="inner")
    
    X = data.drop(columns=["Well_ID", "y_3yr_cum_oil"])
    y = data["y_3yr_cum_oil"].values
    groups = data["Well_ID"].values
    
    # 2. Select Top-30 Features
    logger.info("Selecting Top-30 Features...")
    top_cols = get_top_k_features(X, y, k=30)
    logger.info(f"Using Top-30 Features")
    X_tuned = X[top_cols]
    
    # 3. Tune LightGBM
    lgbm_params, lgbm_rmse = tune_lightgbm(X_tuned, y, groups)
    
    # 4. Tune HGBR
    hgbr_params, hgbr_rmse = tune_hgbr(X_tuned, y, groups)
    
    # 5. Save Results
    results = {
        "lightgbm": {"params": lgbm_params, "rmse": lgbm_rmse},
        "hgbr": {"params": hgbr_params, "rmse": hgbr_rmse}
    }
    
    with open("tuned_stacking_params.txt", "w") as f:
        f.write("="*60 + "\n")
        f.write("TUNED STACKING MODEL PARAMETERS\n")
        f.write("="*60 + "\n\n")
        
        f.write("LightGBM Best RMSE: {:,.0f}\n".format(lgbm_rmse))
        f.write("LightGBM Best Params:\n")
        for k, v in lgbm_params.items():
            f.write(f"  {k}: {v}\n")
        
        f.write("\n")
        f.write("HGBR Best RMSE: {:,.0f}\n".format(hgbr_rmse))
        f.write("HGBR Best Params:\n")
        for k, v in hgbr_params.items():
            f.write(f"  {k}: {v}\n")
    
    logger.info("\n" + "="*60)
    logger.info("TUNING COMPLETE - Results saved to tuned_stacking_params.txt")
    logger.info("="*60)

if __name__ == "__main__":
    main()
