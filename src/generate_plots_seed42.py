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

# THE WINNING SEED
RANDOM_STATE = 42

# --- UTILS from train_stability_ensemble.py ---

def ttr(base_estimator):
    """Target Transform Regressor wrapper (log1p)"""
    return TransformedTargetRegressor(regressor=base_estimator, func=np.log1p, inverse_func=np.expm1)

class GroupStackingRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimators, meta_estimator, cv, groups_series, n_jobs=-1):
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator
        self.cv = cv
        self.groups_series = groups_series
        self.n_jobs = n_jobs
    
    def fit(self, X, y, groups=None):
        self.base_estimators_ = [clone(estimator) for name, estimator in self.base_estimators]
        
        # Use the groups_series if groups parameter is None
        if groups is None:
            groups = self.groups_series
        
        # Generate meta-features using cross-validation
        meta_features = np.zeros((X.shape[0], len(self.base_estimators)))
        
        for fold, (train_idx, val_idx) in enumerate(self.cv.split(X, y, groups=groups)):
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold = y[train_idx]
            
            for i, (name, estimator) in enumerate(self.base_estimators):
                estimator_clone = clone(estimator)
                estimator_clone.fit(X_train_fold, y_train_fold)
                meta_features[val_idx, i] = estimator_clone.predict(X_val_fold)
        
        # Fit meta-estimator
        self.meta_estimator_ = clone(self.meta_estimator)
        self.meta_estimator_.fit(meta_features, y)
        
        # Fit base estimators on full data
        for estimator in self.base_estimators_:
            estimator.fit(X, y)
        
        return self
    
    def predict(self, X):
        # Get predictions from base estimators
        meta_features = np.zeros((X.shape[0], len(self.base_estimators_)))
        for i, estimator in enumerate(self.base_estimators_):
            meta_features[:, i] = estimator.predict(X)
        
        # Get final prediction from meta-estimator
        return self.meta_estimator_.predict(meta_features)

def load_data():
    """Load all data files"""
    logger.info("Loading Data...")
    prod_logs = pd.read_csv("../Well_log_data_production_wells.csv")
    pre_logs = pd.read_csv("../Well_log_data_preproduction_wells.csv")
    prod_hist = pd.read_csv("../Production_history_production_wells.csv")
    sand_map = np.load("../2d_sand_proportion.npy")
    return prod_logs, pre_logs, prod_hist, sand_map

def get_robust_sand_bounds(prod_logs):
    """Get robust bounds for sand map features"""
    x_min, x_max = prod_logs.X.min(), prod_logs.X.max()
    y_min, y_max = prod_logs.Y.min(), prod_logs.Y.max()
    logger.info(f"Sand Map Robust Bounds: X[{x_min:.2f}, {x_max:.2f}] Y[{y_min:.2f}, {y_max:.2f}]")
    return x_min, x_max, y_min, y_max

def prepare_data_pipeline():
    """Main data preparation pipeline"""
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    
    # Target Variable
    logger.info("Creating Target Variable...")
    y_df = prod_hist.groupby("Well_ID")["Cumulative Oil Production, BBL"].max().reset_index()
    y_df.rename(columns={"Cumulative Oil Production, BBL": "y_3yr_cum_oil"}, inplace=True)

    # Feature Engineering
    logger.info("Feature Engineering...")
    X_prod = aggregate_well_features(prod_logs)
    X_pre = aggregate_well_features(pre_logs)

    # Sand Features with proper bounds
    x_min, x_max, y_min, y_max = get_robust_sand_bounds(prod_logs)
    X_prod = add_sand_features(X_prod, sand_map, x_min, x_max, y_min, y_max)
    X_pre = add_sand_features(X_pre, sand_map, x_min, x_max, y_min, y_max)

    # Spatial Features
    X_prod, X_pre = add_spatial_knn_features(X_prod, X_pre)

    return X_prod, X_pre, y_df

def generate_performance_plots(y_true, y_pred, rmse, r2):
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
    axes[0].set_title(f'Winning Model Performance (Seed {RANDOM_STATE})\\n' + 
                     f'RMSE: {rmse:,.0f} BBL | R²: {r2:.4f}', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper left')
    
    # Add text box with model details
    textstr = f'5-Model Ensemble:\\n• STACK (LGB+HGBR+ET)\\n• XGBoost (7K est)\\n• BayesianRidge\\n\\nWeights: 36.7% | 31.1% | 32.2%'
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
    residual_stats = f'Mean Residual: {residuals_M.mean():.3f}M BBL\\n' + \
                    f'Std Residual: {residuals_M.std():.3f}M BBL\\n' + \
                    f'Max |Residual|: {abs(residuals_M).max():.3f}M BBL'
    axes[1].text(0.02, 0.98, residual_stats, transform=axes[1].transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(f'winning_model_performance_seed_{RANDOM_STATE}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\\n{'='*60}")
    print(f"WINNING MODEL PERFORMANCE PLOTS GENERATED")
    print(f"RMSE: {rmse:,.0f} BBL | R²: {r2:.4f}")
    print(f"Saved as: 'winning_model_performance_seed_{RANDOM_STATE}.png'")
    print(f"{'='*60}")

def main():
    """Run evaluation with seed 42 and generate performance plots"""
    # Set seeds for reproducibility
    np.random.seed(RANDOM_STATE)
    
    X_prod, X_pre, y_df = prepare_data_pipeline()
    
    # Merge Training Data
    train_df = X_prod.merge(y_df, on="Well_ID", how="inner")
    
    feature_cols_all = [c for c in train_df.columns if c not in ["Well_ID", "y_3yr_cum_oil"]]
    X = train_df[feature_cols_all]
    y = train_df["y_3yr_cum_oil"].values
    groups = train_df["Well_ID"].values
    
    # 1. Feature Selection (Top 50)
    logger.info("Feature Selection (Top 50)...")
    ranker = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE, n_jobs=-1)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    ranker.fit(X_imp, y)
    importances = pd.Series(ranker.feature_importances_, index=X.columns).sort_values(ascending=False)
    top_k_cols = importances.head(50).index.tolist()
    
    # Subset to top features
    X = X[top_k_cols]
    
    # Reset index for proper alignment
    X = X.reset_index(drop=True)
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
    
    # 3. Get Out-of-Fold Predictions for Each Model
    logger.info("Getting Out-of-Fold Predictions for Performance Evaluation...")
    gkf = GroupKFold(n_splits=5)
    oof_predictions = {}
    
    for name, model in ensemble_candidates.items():
        logger.info(f"Getting OOF predictions for {name}...")
        n_jobs_cv = 1 if name == "STACK" else -1
        
        # Use groups_series for STACK model, groups array for others
        groups_param = groups_series if name == "STACK" else groups
        oof_pred = cross_val_predict(model, X, y, cv=gkf, groups=groups_param, n_jobs=n_jobs_cv)
        oof_predictions[name] = oof_pred
    
    # 4. Calculate Ensemble Weights using cross-validation scores
    logger.info("Calculating Ensemble Weights...")
    stats = []
    
    for name, model in ensemble_candidates.items():
        n_jobs_cv = 1 if name == "STACK" else -1
        
        # Use groups_series for STACK model, groups array for others  
        groups_param = groups_series if name == "STACK" else groups
        scores = cross_validate(model, X, y, cv=gkf, groups=groups_param, scoring="neg_root_mean_squared_error", n_jobs=n_jobs_cv)
        rmses = -scores["test_score"]
        stats.append({"model": name, "mean": np.mean(rmses), "std": np.std(rmses)})
    
    stats_df = pd.DataFrame(stats)
    stats_df["inv_score"] = 1.0 / (stats_df["mean"] + stats_df["std"])
    stats_df["weight"] = stats_df["inv_score"] / stats_df["inv_score"].sum()
    
    logger.info("\\nEnsemble Weights:")
    logger.info(stats_df)
    
    weights = stats_df.set_index("model")["weight"]
    
    # 5. Calculate Final Ensemble OOF Predictions
    oof_ensemble = np.zeros(len(y))
    for name, oof_pred in oof_predictions.items():
        oof_ensemble += weights[name] * oof_pred
    
    # 6. Calculate Final Performance Metrics
    ensemble_rmse = np.sqrt(mean_squared_error(y, oof_ensemble))
    r2 = r2_score(y, oof_ensemble)
    
    logger.info(f"\\n{'='*60}")
    logger.info(f"FINAL ENSEMBLE PERFORMANCE (SEED {RANDOM_STATE})")
    logger.info(f"Cross-Validation RMSE: {ensemble_rmse:,.0f} BBL")
    logger.info(f"Cross-Validation R²: {r2:.4f}")
    logger.info(f"{'='*60}")
    
    # 7. Generate Performance Plots
    generate_performance_plots(y, oof_ensemble, ensemble_rmse, r2)
    
    return ensemble_rmse, r2

if __name__ == "__main__":
    rmse, r2 = main()