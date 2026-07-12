"""
Ensemble Weight Optimization using Nelder-Mead
Finds mathematically optimal weights for Stack + XGBoost + BayesRidge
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
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.base import clone
from scipy.optimize import minimize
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

class SimpleStack:
    """Simplified stack for weight optimization (uses precomputed OOF preds)."""
    def __init__(self, lgbm_oof, hgbr_oof, et_oof, y):
        self.meta_X = np.column_stack([lgbm_oof, hgbr_oof, et_oof])
        self.meta_learner = RidgeCV(alphas=np.logspace(-3, 3, 10))
        self.meta_learner.fit(self.meta_X, y)
    
    def get_oof_pred(self, groups):
        """Return OOF predictions from meta-learner."""
        gkf = GroupKFold(n_splits=5)
        return cross_val_predict(self.meta_learner, self.meta_X, groups=groups, cv=gkf)

def main():
    logger.info("="*60)
    logger.info("ENSEMBLE WEIGHT OPTIMIZATION")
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
    
    tree_pre = SimpleImputer(strategy="median")
    lin_pre = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    gkf = GroupKFold(n_splits=5)
    
    # 3. Define ensemble candidates (same as 2.07M model)
    logger.info("Generating OOF predictions from all ensemble components...")
    
    # Base models for stack
    lgbm_model = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(lgb.LGBMRegressor(
            n_estimators=2500, learning_rate=0.02, num_leaves=64,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
        )))
    ])
    
    hgbr_model = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(HistGradientBoostingRegressor(random_state=RANDOM_STATE)))
    ])
    
    et_model = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(ExtraTreesRegressor(
            n_estimators=1200, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1
        )))
    ])
    
    xgb_model = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(xgb.XGBRegressor(
            n_estimators=7000, learning_rate=0.01, max_depth=4,
            min_child_weight=10, subsample=0.75, colsample_bytree=0.75,
            reg_lambda=3.0, reg_alpha=0.1,
            objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1
        )))
    ])
    
    bayes_model = Pipeline([
        ("pre", lin_pre),
        ("m", ttr(BayesianRidge(compute_score=True)))
    ])
    
    # Generate OOF predictions for each base model in stack
    logger.info("  LGBM OOF...")
    lgbm_oof = cross_val_predict(lgbm_model, X_model, y, cv=gkf, groups=groups, n_jobs=-1)
    
    logger.info("  HGBR OOF...")
    hgbr_oof = cross_val_predict(hgbr_model, X_model, y, cv=gkf, groups=groups, n_jobs=-1)
    
    logger.info("  ET OOF...")
    et_oof = cross_val_predict(et_model, X_model, y, cv=gkf, groups=groups, n_jobs=-1)
    
    # Stack OOF = meta-learner trained on base OOF
    logger.info("  Stack OOF (meta-learner on base predictions)...")
    meta_X = np.column_stack([lgbm_oof, hgbr_oof, et_oof])
    meta_learner = RidgeCV(alphas=np.logspace(-3, 3, 10))
    stack_oof = cross_val_predict(meta_learner, meta_X, y, cv=gkf, groups=groups, n_jobs=-1)
    
    logger.info("  XGBoost OOF...")
    xgb_oof = cross_val_predict(xgb_model, X_model, y, cv=gkf, groups=groups, n_jobs=-1)
    
    logger.info("  BayesRidge OOF...")
    bayes_oof = cross_val_predict(bayes_model, X_model, y, cv=gkf, groups=groups, n_jobs=-1)
    
    # 4. Calculate current (inverse-variance) weights for comparison
    def get_rmse(pred):
        return np.sqrt(np.mean((y - pred)**2))
    
    def get_std(pred):
        # Std of fold-level errors
        errors = []
        for train_idx, test_idx in gkf.split(X_model, y, groups=groups):
            fold_rmse = np.sqrt(np.mean((y[test_idx] - pred[test_idx])**2))
            errors.append(fold_rmse)
        return np.std(errors)
    
    current_weights = {}
    for name, oof in [("STACK", stack_oof), ("XGBoost", xgb_oof), ("BayesRidge", bayes_oof)]:
        rmse = get_rmse(oof)
        std = get_std(oof)
        current_weights[name] = 1.0 / (rmse + std)
        logger.info(f"  {name}: RMSE={rmse:,.0f}, Std={std:,.0f}")
    
    total = sum(current_weights.values())
    current_weights = {k: v/total for k, v in current_weights.items()}
    logger.info(f"\nCurrent (Inverse-Variance) Weights: {current_weights}")
    
    current_pred = (current_weights["STACK"] * stack_oof + 
                    current_weights["XGBoost"] * xgb_oof + 
                    current_weights["BayesRidge"] * bayes_oof)
    current_rmse = get_rmse(current_pred)
    logger.info(f"Current Ensemble RMSE: {current_rmse:,.0f}")
    
    # 5. Optimize weights using Nelder-Mead
    logger.info("\n" + "="*60)
    logger.info("OPTIMIZING WEIGHTS (Nelder-Mead)")
    logger.info("="*60)
    
    def objective(w):
        # Softmax to ensure weights sum to 1 and are positive
        exp_w = np.exp(w)
        weights = exp_w / exp_w.sum()
        
        pred = weights[0] * stack_oof + weights[1] * xgb_oof + weights[2] * bayes_oof
        rmse = np.sqrt(np.mean((y - pred)**2))
        return rmse
    
    # Start from equal weights
    w0 = np.array([0.0, 0.0, 0.0])
    
    result = minimize(objective, w0, method='Nelder-Mead', 
                      options={'maxiter': 1000, 'xatol': 1e-8, 'fatol': 1e-8})
    
    # Convert optimized weights back
    exp_w = np.exp(result.x)
    opt_weights = exp_w / exp_w.sum()
    
    logger.info(f"\nOptimized Weights:")
    logger.info(f"  STACK:     {opt_weights[0]:.4f}")
    logger.info(f"  XGBoost:   {opt_weights[1]:.4f}")
    logger.info(f"  BayesRidge: {opt_weights[2]:.4f}")
    
    opt_pred = opt_weights[0] * stack_oof + opt_weights[1] * xgb_oof + opt_weights[2] * bayes_oof
    opt_rmse = get_rmse(opt_pred)
    
    logger.info(f"\nOptimized Ensemble RMSE: {opt_rmse:,.0f}")
    logger.info(f"Improvement: {current_rmse - opt_rmse:,.0f} ({(current_rmse - opt_rmse)/current_rmse*100:.2f}%)")
    
    # 6. Also try grid search over weight space for validation
    logger.info("\n" + "="*60)
    logger.info("GRID SEARCH VALIDATION")
    logger.info("="*60)
    
    best_grid_rmse = float('inf')
    best_grid_weights = None
    
    for w1 in np.arange(0.0, 1.05, 0.05):  # STACK weight
        for w2 in np.arange(0.0, 1.05 - w1, 0.05):  # XGBoost weight
            w3 = 1.0 - w1 - w2  # BayesRidge weight
            if w3 < 0:
                continue
            
            pred = w1 * stack_oof + w2 * xgb_oof + w3 * bayes_oof
            rmse = np.sqrt(np.mean((y - pred)**2))
            
            if rmse < best_grid_rmse:
                best_grid_rmse = rmse
                best_grid_weights = (w1, w2, w3)
    
    logger.info(f"Grid Search Best Weights: STACK={best_grid_weights[0]:.2f}, XGB={best_grid_weights[1]:.2f}, Bayes={best_grid_weights[2]:.2f}")
    logger.info(f"Grid Search Best RMSE: {best_grid_rmse:,.0f}")
    
    # 7. Summary
    logger.info("\n" + "="*60)
    logger.info("SUMMARY")
    logger.info("="*60)
    logger.info(f"Baseline (Inverse-Variance): {current_rmse:,.0f}")
    logger.info(f"Nelder-Mead Optimized:       {opt_rmse:,.0f}")
    logger.info(f"Grid Search Optimized:       {best_grid_rmse:,.0f}")
    
    final_best = min(opt_rmse, best_grid_rmse)
    improvement = current_rmse - final_best
    logger.info(f"\nBest Possible RMSE: {final_best:,.0f}")
    logger.info(f"Total Improvement: {improvement:,.0f}")

if __name__ == "__main__":
    main()
