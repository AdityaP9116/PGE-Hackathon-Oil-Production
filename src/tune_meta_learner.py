"""
Meta-Learner Grid Search for Stacking Ensemble
Tests: RidgeCV, BayesianRidge, ElasticNetCV, Lasso
Thorough evaluation with 5-Fold GroupKFold
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV, ElasticNetCV, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.base import clone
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

def generate_base_oof_predictions(X_model, y, groups):
    """Generate OOF predictions from base models (LGBM, HGBR, ET)."""
    logger.info("Generating OOF predictions from base models...")
    
    tree_pre = SimpleImputer(strategy="median")
    gkf = GroupKFold(n_splits=5)
    
    # Base models (same as working 2.07M configuration)
    base_models = {
        "LGBM": Pipeline([
            ("pre", tree_pre),
            ("m", ttr(lgb.LGBMRegressor(
                n_estimators=2500, learning_rate=0.02, num_leaves=64,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
            )))
        ]),
        "HGBR": Pipeline([
            ("pre", tree_pre),
            ("m", ttr(HistGradientBoostingRegressor(random_state=RANDOM_STATE)))
        ]),
        "ET": Pipeline([
            ("pre", tree_pre),
            ("m", ttr(ExtraTreesRegressor(
                n_estimators=1200, min_samples_leaf=2,
                random_state=RANDOM_STATE, n_jobs=-1
            )))
        ])
    }
    
    # Generate OOF predictions for each base model
    oof_preds = {}
    for name, model in base_models.items():
        logger.info(f"  Generating OOF for {name}...")
        oof_preds[name] = cross_val_predict(
            model, X_model, y,
            cv=gkf, groups=groups,
            n_jobs=-1
        )
    
    # Stack as features for meta-learner
    meta_X = np.column_stack([oof_preds[n] for n in ["LGBM", "HGBR", "ET"]])
    return meta_X

def define_meta_learner_grid():
    """Define all meta-learner configurations to test."""
    configs = []
    
    # 1. RidgeCV with different alpha ranges
    for alpha_range in [
        np.logspace(-4, 4, 15),
        np.logspace(-6, 2, 15),
        np.logspace(-2, 6, 15)
    ]:
        configs.append({
            "name": f"RidgeCV_range_{alpha_range[0]:.0e}_{alpha_range[-1]:.0e}",
            "estimator": RidgeCV(alphas=alpha_range)
        })
    
    # 2. BayesianRidge with different hyperparameters
    for alpha_1 in [1e-7, 1e-6, 1e-5]:
        for lambda_1 in [1e-7, 1e-6, 1e-5]:
            configs.append({
                "name": f"BayesianRidge_a{alpha_1:.0e}_l{lambda_1:.0e}",
                "estimator": BayesianRidge(alpha_1=alpha_1, lambda_1=lambda_1, compute_score=True)
            })
    
    # 3. ElasticNetCV with different l1_ratios
    for l1_ratio in [0.1, 0.5, 0.9]:
        configs.append({
            "name": f"ElasticNetCV_l1r_{l1_ratio}",
            "estimator": ElasticNetCV(l1_ratio=l1_ratio, alphas=np.logspace(-4, 2, 20), cv=5)
        })
    
    # 4. Lasso (pure L1) with different alphas
    for alpha in [0.001, 0.01, 0.1, 1.0]:
        configs.append({
            "name": f"Lasso_a{alpha}",
            "estimator": Lasso(alpha=alpha)
        })
    
    # 5. Ridge (non-CV) with specific alphas
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        configs.append({
            "name": f"Ridge_a{alpha}",
            "estimator": Ridge(alpha=alpha)
        })
    
    return configs

def evaluate_meta_learner(meta_X, y, groups, meta_estimator):
    """Evaluate a meta-learner using GroupKFold."""
    gkf = GroupKFold(n_splits=5)
    
    # Generate OOF predictions from meta-learner
    meta_oof = cross_val_predict(
        meta_estimator, meta_X, y,
        cv=gkf, groups=groups,
        n_jobs=-1
    )
    
    # Calculate RMSE
    rmse = np.sqrt(np.mean((y - meta_oof)**2))
    return rmse

def main():
    logger.info("="*60)
    logger.info("META-LEARNER GRID SEARCH")
    logger.info("="*60)
    
    # 1. Load & Prepare
    logger.info("Loading data...")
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
    X_model = X[top_cols]
    
    # 3. Generate base model OOF predictions
    meta_X = generate_base_oof_predictions(X_model, y, groups)
    
    # 4. Test each meta-learner configuration
    logger.info("\n" + "="*60)
    logger.info("TESTING META-LEARNER CONFIGURATIONS")
    logger.info("="*60)
    
    configs = define_meta_learner_grid()
    logger.info(f"Total configurations to test: {len(configs)}")
    
    results = []
    for i, config in enumerate(configs):
        name = config["name"]
        estimator = clone(config["estimator"])
        
        try:
            rmse = evaluate_meta_learner(meta_X, y, groups, estimator)
            logger.info(f"[{i+1}/{len(configs)}] {name}: RMSE = {rmse:,.0f}")
            results.append({"name": name, "rmse": rmse})
        except Exception as e:
            logger.warning(f"[{i+1}/{len(configs)}] {name}: FAILED - {str(e)}")
            results.append({"name": name, "rmse": float('inf')})
    
    # 5. Report best configuration
    results_df = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
    
    logger.info("\n" + "="*60)
    logger.info("RESULTS (Top 10)")
    logger.info("="*60)
    for i, row in results_df.head(10).iterrows():
        logger.info(f"{i+1}. {row['name']}: RMSE = {row['rmse']:,.0f}")
    
    best = results_df.iloc[0]
    logger.info(f"\nBEST META-LEARNER: {best['name']} with RMSE = {best['rmse']:,.0f}")
    
    # 6. Save results
    results_df.to_csv("meta_learner_grid_results.csv", index=False)
    logger.info("Saved results to meta_learner_grid_results.csv")

if __name__ == "__main__":
    main()
