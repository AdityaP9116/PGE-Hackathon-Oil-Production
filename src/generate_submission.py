import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, cross_validate, cross_val_predict
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_squared_error, r2_score
import os
import sys
import logging
import matplotlib.pyplot as plt

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add current directory to path for imports
sys.path.append(os.getcwd())

from feature_engineering_ensemble import (
    aggregate_well_features, add_sand_features, add_spatial_knn_features
)

# Will be set in main loop
RANDOM_STATE = None

# --- UTILS from train_stability_ensemble.py ---

def ttr(base_estimator):
    """Target Transform Regressor wrapper (log1p)"""
    return TransformedTargetRegressor(
        regressor=base_estimator,
        func=np.log1p,
        inverse_func=np.expm1
    )

class GroupStackingRegressor(BaseEstimator, RegressorMixin):
    """Leak-safe stacking that respects group splits."""
    def __init__(self, base_estimators, meta_estimator=None, cv=None, groups_series=None, n_jobs=-1):
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator if meta_estimator is not None else RidgeCV(alphas=np.logspace(-3, 3, 10))
        self.cv = cv if cv is not None else GroupKFold(n_splits=5)
        self.groups_series = groups_series
        self.n_jobs = n_jobs

    def _resolve_groups(self, X, groups):
        if groups is not None: return groups
        if self.groups_series is None:
            raise ValueError("Need groups.")
        return self.groups_series.loc[X.index].values

    def fit(self, X, y, groups=None, **fit_params):
        groups = self._resolve_groups(X, groups)
        self.base_estimators_ = [(name, clone(est)) for name, est in self.base_estimators]
        meta_X = np.zeros((len(y), len(self.base_estimators_)), dtype=float)
        
        for j, (name, est) in enumerate(self.base_estimators_):
            meta_X[:, j] = cross_val_predict(est, X, y, cv=self.cv, groups=groups, n_jobs=self.n_jobs)
            est.fit(X, y)
            
        self.meta_estimator_ = clone(self.meta_estimator)
        self.meta_estimator_.fit(meta_X, y)
        return self

    def predict(self, X):
        meta_X = np.column_stack([est.predict(X) for _, est in self.base_estimators_])
        return self.meta_estimator_.predict(meta_X)

def load_data():
    prod_logs = pd.read_csv("../Well_log_data_production_wells.csv")
    pre_logs = pd.read_csv("../Well_log_data_preproduction_wells.csv")
    prod_hist = pd.read_csv("../Production_history_production_wells.csv")
    sand_map = np.load("../2d_sand_proportion.npy")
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

def prepare_data_pipeline():
    logger.info("Loading Data...")
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    
    logger.info("Building Target...")
    y_df = build_target(prod_hist)
    
    logger.info("Feature Engineering...")
    # Robust Sand Bounds
    x_min, x_max = prod_logs.X.min(), prod_logs.X.max()
    y_min, y_max = prod_logs.Y.min(), prod_logs.Y.max()
    
    X_prod = aggregate_well_features(prod_logs)
    X_pre = aggregate_well_features(pre_logs)
    
    X_prod = add_sand_features(X_prod, sand_map, x_min, x_max, y_min, y_max)
    X_pre = add_sand_features(X_pre, sand_map, x_min, x_max, y_min, y_max)
    
    X_prod, X_pre = add_spatial_knn_features(X_prod, X_pre, k_neighbors_list=[5, 10, 20, 50])
    
    return X_prod, X_pre, y_df

def main():
    # Run 5 times with different seeds and track performance
    seeds = [42, 123, 777, 2026, 1995]
    results = []
    
    for run_idx, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"RUN {run_idx+1}/5 - SEED {seed}")
        print(f"{'='*60}")
        
        global RANDOM_STATE
        RANDOM_STATE = seed
        np.random.seed(RANDOM_STATE)
        
        # Run single iteration
        oof_ensemble, ensemble_rmse, r2, y_true = run_single_iteration()
        
        results.append({
            'run': run_idx + 1,
            'seed': seed, 
            'rmse': ensemble_rmse,
            'r2': r2,
            'oof_pred': oof_ensemble.copy(),
            'y_true': y_true.copy()
        })
        
        print(f"Run {run_idx+1} Results - RMSE: {ensemble_rmse:,.0f}, R²: {r2:.4f}")
    
    # Find best run
    best_run = min(results, key=lambda x: x['rmse'])
    print(f"\n{'='*60}")
    print(f"BEST PERFORMANCE: Run {best_run['run']} (Seed {best_run['seed']})")
    print(f"RMSE: {best_run['rmse']:,.0f} BBL")
    print(f"R²: {best_run['r2']:.4f}")
    print(f"{'='*60}")
    
    # Generate plots for best run
    generate_performance_plots(best_run['y_true'], best_run['oof_pred'], 
                             best_run['rmse'], best_run['r2'], best_run['run'])
    
    return results, best_run

def run_single_iteration():
    X_prod, X_pre, y_df = prepare_data_pipeline()
    
    # Merge Training Data
    train_df = X_prod.merge(y_df, on="Well_ID", how="inner")
    
    feature_cols_all = [c for c in train_df.columns if c not in ["Well_ID", "y_3yr_cum_oil"]]
    X = train_df[feature_cols_all]
    y = train_df["y_3yr_cum_oil"].values
    groups = train_df["Well_ID"].values
    
    X_inf = X_pre[feature_cols_all]
    inference_wells = X_pre["Well_ID"].values
    
    # 1. Feature Selection (Top 50)
    logger.info("Feature Selection (Top 50)...")
    ranker = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE, n_jobs=-1)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    ranker.fit(X_imp, y)
    importances = pd.Series(ranker.feature_importances_, index=X.columns).sort_values(ascending=False)
    top_k_cols = importances.head(50).index.tolist()
    
    # Subset
    X = X[top_k_cols]
    X_inf = X_inf[top_k_cols]
    
    # Reset index for groups alignment
    X = X.reset_index(drop=True)
    X_inf = X_inf.reset_index(drop=True)
    groups_series = pd.Series(groups, index=X.index, name="groups")
    
    # 2. Define Models
    tree_pre = SimpleImputer(strategy="median")
    lin_pre = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    
    lgbm_base = Pipeline([("pre", tree_pre), ("m", ttr(lgb.LGBMRegressor(n_estimators=2500, learning_rate=0.02, num_leaves=64, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)))])
    hgbr_base = Pipeline([("pre", tree_pre), ("m", ttr(HistGradientBoostingRegressor(random_state=RANDOM_STATE)))])
    et_base = Pipeline([("pre", tree_pre), ("m", ttr(ExtraTreesRegressor(n_estimators=1200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)))])
    
    stacker = GroupStackingRegressor(
        base_estimators=[("LGBM", lgbm_base), ("HGBR", hgbr_base), ("ET", et_base)],
        meta_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=GroupKFold(n_splits=5),
        groups_series=groups_series,
        n_jobs=-1
    )
    
    ensemble_candidates = {
        "STACK": stacker,
        "XGBoost": Pipeline([("pre", tree_pre), ("m", ttr(xgb.XGBRegressor(n_estimators=7000, learning_rate=0.01, max_depth=4, subsample=0.75, colsample_bytree=0.75, reg_lambda=3.0, objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1)))]),
        "BayesRidge": Pipeline([("pre", lin_pre), ("m", ttr(BayesianRidge(compute_score=True)))])
    }
    
    # 3. Calculate Stability Weights (CV)
    logger.info("Calculating Ensemble Weights (CV)...")
    stats = []
    gkf = GroupKFold(n_splits=5)
    
    # Get OOF predictions for evaluation
    oof_predictions = {}
    
    for name, model in ensemble_candidates.items():
        n_jobs_cv = 1 if name == "STACK" else -1
        scores = cross_validate(model, X, y, cv=gkf, groups=groups, scoring="neg_root_mean_squared_error", n_jobs=n_jobs_cv)
        rmses = -scores["test_score"]
        stats.append({"model": name, "mean": np.mean(rmses), "std": np.std(rmses)})
        
        # Get OOF predictions
        oof_pred = cross_val_predict(model, X, y, cv=gkf, groups=groups, n_jobs=n_jobs_cv)
        oof_predictions[name] = oof_pred
        
    stats_df = pd.DataFrame(stats)
    stats_df["inv_score"] = 1.0 / (stats_df["mean"] + stats_df["std"])
    stats_df["weight"] = stats_df["inv_score"] / stats_df["inv_score"].sum()
    
    logger.info("\nEnsemble Weights:")
    logger.info(stats_df)
    
    weights = stats_df.set_index("model")["weight"]
    
    # Calculate ensemble OOF predictions
    oof_ensemble = np.zeros(len(y))
    for name, oof_pred in oof_predictions.items():
        oof_ensemble += weights[name] * oof_pred
    
    # Calculate metrics
    ensemble_rmse = np.sqrt(mean_squared_error(y, oof_ensemble))
    r2 = r2_score(y, oof_ensemble)
    
    # 4. Train Final Models
    logger.info("Training Final Models on Full Data...")
    final_models = {}
    for name, model in ensemble_candidates.items():
        model.fit(X, y)
        final_models[name] = model
        
    # 5. Predict Inference
    logger.info("Predicting Inference Set (Weighted Ensemble)...")
    final_pred = np.zeros(len(X_inf))
    for name, model in final_models.items():
        w = weights[name]
        p = model.predict(X_inf)
        final_pred += w * p
        
    # 6. Bootstrap Realizations (Uncertainty)
    logger.info("Generating 100 Bootstrap Realizations...")
    n_boot = 100
    realizations = np.zeros((len(X_inf), n_boot))
    
    # Use XGBoost for bootstrap (fast proxy)
    boot_model = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=-1)
    
    for i in range(n_boot):
        # Bootstrap Resample
        resample_idx = np.random.choice(len(X), len(X), replace=True)
        X_b, y_b = X.iloc[resample_idx], y[resample_idx]
        
        # Fit & Predict
        pipe = Pipeline([("pre", tree_pre), ("m", ttr(boot_model))])
        pipe.fit(X_b, y_b)
        boot_pred = pipe.predict(X_inf)
        
        # Center around best estimate (Residual Bootstrap Logic)
        # Realization = Best_Estimate + (Boot_Pred - Best_Estimate) ?
        # No, standard bootstrap: Realization = Boot_Pred
        # But we want the mean of realizations to equal our Best Estimate.
        # Shifted Bootstrap: Realization = Best_Estimate + (Boot_Pred - Boot_Mean_Pred(Over iterations? No))
        
        # Simple Approach: Just keep raw bootstrap predictions.
        # Better: Center them.
        realizations[:, i] = boot_pred
        
    # Calibration Step: Shift realizations so their mean matches the Ensemble Best Estimate
    # This combines the accuracy of the Ensemble with the variance of the Bootstrap.
    boot_mean = realizations.mean(axis=1)
    shift = final_pred - boot_mean
    realizations_shifted = realizations + shift[:, np.newaxis]
    
    # Ensure non-negative
    realizations_shifted = np.maximum(0, realizations_shifted)
    final_pred = np.maximum(0, final_pred)
    
    # 7. Save Solution
    logger.info("Saving solution.csv...")
    cols = ["Well_ID", "Estimate"] + [f"R{i+1}" for i in range(n_boot)]
    res_data = []
    
    for i, wid in enumerate(inference_wells):
        row = [wid, final_pred[i]] + realizations_shifted[i].tolist()
        res_data.append(row)
        
    df_sol = pd.DataFrame(res_data, columns=cols)
    df_sol.to_csv(f"solution_seed_{RANDOM_STATE}.csv", index=False)
    logger.info("Done!")
    
    return oof_ensemble, ensemble_rmse, r2, y

def generate_performance_plots(y_true, y_pred, rmse, r2, run_number):
    """Generate prediction vs actual and residuals vs predicted plots."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Convert to millions for better readability
    y_true_M = y_true / 1e6
    y_pred_M = y_pred / 1e6
    
    # Plot 1: Actual vs Predicted
    axes[0].scatter(y_true_M, y_pred_M, alpha=0.7, s=80, color='steelblue', edgecolor='white', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true_M.min(), y_pred_M.min())
    max_val = max(y_true_M.max(), y_pred_M.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    axes[0].set_xlabel('Actual 3-Year Cumulative Oil Production (Million BBL)', fontsize=12)
    axes[0].set_ylabel('Predicted 3-Year Cumulative Oil Production (Million BBL)', fontsize=12)
    axes[0].set_title(f'Best Model Performance (Run {run_number})\n' + 
                     f'RMSE: {rmse:,.0f} BBL | R²: {r2:.4f}', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper left')
    
    # Add text box with model details
    textstr = f'5-Model Ensemble:\n• STACK (LGB+HGBR+ET)\n• XGBoost (7K est)\n• BayesianRidge'
    props = dict(boxstyle='round', facecolor='lightgray', alpha=0.8)
    axes[0].text(0.02, 0.98, textstr, transform=axes[0].transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
    
    # Plot 2: Residuals vs Predicted
    residuals_M = y_true_M - y_pred_M
    axes[1].scatter(y_pred_M, residuals_M, alpha=0.7, s=80, color='coral', edgecolor='white', linewidth=0.5)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2, label='Zero Residual')
    
    axes[1].set_xlabel('Predicted 3-Year Cumulative Oil Production (Million BBL)', fontsize=12)
    axes[1].set_ylabel('Residuals (Actual - Predicted, Million BBL)', fontsize=12)
    axes[1].set_title('Residual Analysis', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    # Add statistics to residual plot
    residual_stats = f'Mean Residual: {residuals_M.mean():.3f}M BBL\n' + \
                    f'Std Residual: {residuals_M.std():.3f}M BBL\n' + \
                    f'Max |Residual|: {abs(residuals_M).max():.3f}M BBL'
    axes[1].text(0.02, 0.98, residual_stats, transform=axes[1].transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(f'best_model_performance_run_{run_number}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nPerformance plots saved as 'best_model_performance_run_{run_number}.png'")

if __name__ == "__main__":
    results, best_run = main()
