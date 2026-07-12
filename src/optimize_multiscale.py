"""
Full Multi-Scale Optimization Pipeline
1. Feature Grid Search (K=30, 50, 75, 100 features)
2. Hyperparameter Tuning for LightGBM with best K
3. Report best configuration
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, cross_validate, GridSearchCV
from sklearn.base import clone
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

def prepare_features_multiscale(prod_logs, pre_logs, sand_map):
    """Prepare features WITH multi-scale spatial features."""
    logger.info("Preparing multi-scale features...")
    
    X_prod_base = aggregate_well_features(prod_logs)
    X_pre_base = aggregate_well_features(pre_logs)
    
    x_min, x_max, y_min, y_max = get_robust_sand_bounds(prod_logs)
    X_prod_sand = add_sand_features(X_prod_base, sand_map, x_min, x_max, y_min, y_max)
    X_pre_sand = add_sand_features(X_pre_base, sand_map, x_min, x_max, y_min, y_max)
    
    # Multi-scale spatial features (k=5, 10, 20, 50)
    X_prod_final, X_pre_final = add_spatial_knn_features(X_prod_sand, X_pre_sand)
    
    return X_prod_final, X_pre_final

def get_top_k_features(X, y, k):
    """Select top K features using XGBoost importance."""
    ranker = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, 
                               random_state=RANDOM_STATE, n_jobs=-1)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    ranker.fit(X_imp, y)
    importances = pd.Series(ranker.feature_importances_, index=X.columns).sort_values(ascending=False)
    return importances.head(k).index.tolist()

def ttr(base_estimator):
    return TransformedTargetRegressor(
        regressor=base_estimator,
        func=np.log1p,
        inverse_func=np.expm1
    )

def evaluate_ensemble(X_model, y, groups):
    """Evaluate the full stacking ensemble with given features."""
    tree_pre = SimpleImputer(strategy="median")
    lin_pre = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    gkf = GroupKFold(n_splits=5)
    
    # Simplified evaluation - just XGBoost for speed
    model = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(xgb.XGBRegressor(
            n_estimators=5000, learning_rate=0.01, max_depth=4,
            min_child_weight=10, subsample=0.75, colsample_bytree=0.75,
            reg_lambda=3.0, reg_alpha=0.1,
            objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1
        )))
    ])
    
    cv_scores = cross_validate(
        model, X_model, y,
        cv=gkf, groups=groups,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )
    
    rmses = -cv_scores["test_score"]
    return np.mean(rmses), np.std(rmses)

def main():
    logger.info("="*60)
    logger.info("FULL MULTI-SCALE OPTIMIZATION PIPELINE")
    logger.info("="*60)
    
    # 1. Load & Prepare
    logger.info("Loading data...")
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    X_prod, _ = prepare_features_multiscale(prod_logs, pre_logs, sand_map)
    y_df = build_target(prod_hist)
    
    data = X_prod.merge(y_df, on="Well_ID", how="inner")
    
    X = data.drop(columns=["Well_ID", "y_3yr_cum_oil"])
    y = data["y_3yr_cum_oil"].values
    groups = data["Well_ID"].values
    
    logger.info(f"Total features available: {X.shape[1]}")
    
    # 2. Feature Grid Search
    logger.info("\n" + "="*60)
    logger.info("PHASE 1: FEATURE COUNT GRID SEARCH")
    logger.info("="*60)
    
    k_values = [30, 50, 75, 100]
    feature_results = []
    
    for k in k_values:
        logger.info(f"\nTesting K={k} features...")
        top_cols = get_top_k_features(X, y, k)
        X_k = X[top_cols]
        
        mean_rmse, std_rmse = evaluate_ensemble(X_k, y, groups)
        logger.info(f"K={k}: RMSE={mean_rmse:,.0f} ± {std_rmse:,.0f}")
        
        feature_results.append({
            "k": k,
            "rmse_mean": mean_rmse,
            "rmse_std": std_rmse,
            "top_features": top_cols
        })
    
    # Find best K
    results_df = pd.DataFrame(feature_results)
    best_k_row = results_df.loc[results_df["rmse_mean"].idxmin()]
    best_k = int(best_k_row["k"])
    best_features = best_k_row["top_features"]
    
    logger.info(f"\nBest K={best_k} with RMSE={best_k_row['rmse_mean']:,.0f}")
    
    # 3. Hyperparameter Tuning for LightGBM with best K
    logger.info("\n" + "="*60)
    logger.info(f"PHASE 2: LIGHTGBM TUNING (K={best_k})")
    logger.info("="*60)
    
    X_best = X[best_features]
    
    tree_pre = SimpleImputer(strategy="median")
    pipeline = Pipeline([
        ("pre", tree_pre),
        ("m", lgb.LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1))
    ])
    
    model = ttr(pipeline)
    
    param_grid = {
        "regressor__m__n_estimators": [2000, 3000, 4000],
        "regressor__m__learning_rate": [0.01, 0.02, 0.03],
        "regressor__m__num_leaves": [31, 48, 64],
        "regressor__m__reg_lambda": [0.5, 1.0, 2.0],
    }
    
    gkf = GroupKFold(n_splits=5)
    
    search = GridSearchCV(
        model,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=gkf,
        verbose=1,
        n_jobs=-1
    )
    
    search.fit(X_best, y, groups=groups)
    
    logger.info(f"\nBest LightGBM RMSE: {-search.best_score_:,.0f}")
    logger.info(f"Best LightGBM Params: {search.best_params_}")
    
    # 4. Summary
    logger.info("\n" + "="*60)
    logger.info("OPTIMIZATION SUMMARY")
    logger.info("="*60)
    logger.info(f"Best Feature Count: K={best_k}")
    logger.info(f"Best Feature Selection RMSE: {best_k_row['rmse_mean']:,.0f}")
    logger.info(f"Best Tuned LightGBM RMSE: {-search.best_score_:,.0f}")
    logger.info(f"Best LightGBM Params: {search.best_params_}")
    
    # 5. Save results
    with open("multiscale_optimization_results.txt", "w") as f:
        f.write("MULTI-SCALE OPTIMIZATION RESULTS\n")
        f.write("="*60 + "\n\n")
        f.write(f"Best Feature Count: K={best_k}\n")
        f.write(f"Best Feature Selection RMSE: {best_k_row['rmse_mean']:,.0f}\n")
        f.write(f"Best Tuned LightGBM RMSE: {-search.best_score_:,.0f}\n\n")
        f.write("Best LightGBM Params:\n")
        for k, v in search.best_params_.items():
            f.write(f"  {k}: {v}\n")
        f.write(f"\nTop {best_k} Features:\n")
        for feat in best_features:
            f.write(f"  - {feat}\n")
    
    logger.info("\nSaved results to multiscale_optimization_results.txt")

if __name__ == "__main__":
    main()
