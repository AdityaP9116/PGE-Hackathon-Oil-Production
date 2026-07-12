import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.base import BaseEstimator, RegressorMixin, clone
import os
import sys

# Setup
sys.path.append(os.getcwd())
try:
    from src.feature_engineering_ensemble import (
        aggregate_well_features, add_sand_features, add_spatial_knn_features
    )
except ImportError:
    sys.path.append(os.path.join(os.getcwd(), '..'))
    from src.feature_engineering_ensemble import (
        aggregate_well_features, add_sand_features, add_spatial_knn_features
    )

# Style
plt.style.use('ggplot')
sns.set_palette("viridis")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# --- UTILS ---

def ttr(base_estimator):
    """Target Transform Regressor wrapper (log1p)"""
    return TransformedTargetRegressor(
        regressor=base_estimator,
        func=np.log1p,
        inverse_func=np.expm1
    )

class GroupStackingRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimators, meta_estimator=None, cv=None, groups_series=None, n_jobs=-1):
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator if meta_estimator is not None else RidgeCV(alphas=np.logspace(-3, 3, 10))
        self.cv = cv if cv is not None else GroupKFold(n_splits=5)
        self.groups_series = groups_series
        self.n_jobs = n_jobs

    def _resolve_groups(self, X, groups):
        if groups is not None: return groups
        if self.groups_series is None: raise ValueError("Need groups.")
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

# --- PLOTS ---

def plot_pred_vs_actual(y_true, y_pred, output_dir):
    print("Generating Pred vs Actual Plot...")
    mse = np.mean((y_true - y_pred)**2)
    rmse = np.sqrt(mse)
    r2 = 1 - (mse / np.var(y_true))
    
    plt.figure(figsize=(9, 9))
    y_true_m = y_true / 1e6
    y_pred_m = y_pred / 1e6
    max_val = max(y_true_m.max(), y_pred_m.max()) * 1.05
    plt.plot([0, max_val], [0, max_val], 'r--', alpha=0.6, label='Ideal', linewidth=2)
    plt.scatter(y_true_m, y_pred_m, alpha=0.7, edgecolors='white', s=100, color='#2b7bba')
    
    plt.title(f"Prediction vs Actual (LOOCV Ensemble)\nRMSE = {rmse/1e6:.2f}M BBL", fontsize=16)
    plt.xlabel("Actual Production (Million BBL)")
    plt.ylabel("Predicted Production (Million BBL)")
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    
    stats_text = f"RMSE: {rmse:,.0f}\nR²: {r2:.2f}"
    plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes, fontsize=12, 
             verticalalignment='top', bbox=dict(facecolor='white', alpha=0.9, boxstyle='round'))
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/2_pred_vs_actual.png", dpi=300)
    plt.savefig(f"{output_dir}/model_visualization.png", dpi=300)
    plt.close()

def plot_residual_analysis(y_true, y_pred, output_dir):
    print("Generating Residual Analysis...")
    residuals = y_pred - y_true
    
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred / 1e6, residuals / 1e6, alpha=0.7, edgecolors='k', color='purple')
    plt.axhline(0, color='r', linestyle='--')
    plt.title("Residuals vs Predicted", fontsize=16)
    plt.xlabel("Predicted (Million BBL)")
    plt.ylabel("Residual (Million BBL)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/3a_residuals_vs_pred.png", dpi=300)
    plt.close()
    
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals / 1e6, kde=True, color='teal', bins=20)
    plt.axvline(0, color='r', linestyle='--')
    plt.title("Error Distribution", fontsize=16)
    plt.xlabel("Error (Million BBL)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/3b_error_distribution.png", dpi=300)
    plt.close()

def main():
    os.makedirs("figures", exist_ok=True)
    
    # 1. Load Data
    prod_logs = pd.read_csv("Well_log_data_production_wells.csv")
    pre_logs = pd.read_csv("Well_log_data_preproduction_wells.csv")
    prod_hist = pd.read_csv("Production_history_production_wells.csv")
    sand_map = np.load("2d_sand_proportion.npy")
    
    prod_hist["Date"] = pd.to_datetime(prod_hist["Date"])
    oil_col = "Cumulative Oil Production, BBL"
    START = pd.Timestamp("2022-12-01")
    END = pd.Timestamp("2025-11-01")
    ys = []
    for wid, g in prod_hist.sort_values("Date").groupby("Well_ID"):
        d_start = g[g["Date"] <= START]
        d_end = g[g["Date"] <= END]
        val = max(0.0, (d_end.iloc[-1][oil_col] if len(d_end)>0 else 0) - (d_start.iloc[-1][oil_col] if len(d_start)>0 else 0))
        ys.append((wid, val))
    y_df = pd.DataFrame(ys, columns=["Well_ID", "y"])

    # Features
    x_min, x_max = prod_logs.X.min(), prod_logs.X.max()
    y_min, y_max = prod_logs.Y.min(), prod_logs.Y.max()
    X = aggregate_well_features(prod_logs)
    X = add_sand_features(X, sand_map, x_min, x_max, y_min, y_max)
    X, _ = add_spatial_knn_features(X, aggregate_well_features(pre_logs), [5, 10, 20, 50])
    
    data = X.merge(y_df, on="Well_ID")
    y = data["y"].values
    groups = data["Well_ID"].values
    X_model = data.drop(columns=["Well_ID", "y", "X", "Y"])
    
    # Feature Selection (Top 50)
    print("Selecting features...")
    ranker = xgb.XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05, n_jobs=-1, random_state=42)
    X_imp = SimpleImputer(strategy="median").fit_transform(X_model)
    ranker.fit(X_imp, y)
    importances = pd.Series(ranker.feature_importances_, index=X_model.columns).sort_values(ascending=False)
    top_cols = importances.head(50).index.tolist()
    X_sel = X_model[top_cols].reset_index(drop=True)
    groups_series = pd.Series(groups, index=X_sel.index, name="groups")
    
    # Define Models
    tree_pre = SimpleImputer(strategy="median")
    lin_pre = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    
    stacker = GroupStackingRegressor(
        base_estimators=[
            ("LGBM", Pipeline([("pre", tree_pre), ("m", ttr(lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.02, num_leaves=64, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=-1)))])),
            ("HGBR", Pipeline([("pre", tree_pre), ("m", ttr(HistGradientBoostingRegressor(learning_rate=0.1)))])),
            ("ET", Pipeline([("pre", tree_pre), ("m", ttr(ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, n_jobs=-1)))])),
        ],
        meta_estimator=RidgeCV(), cv=GroupKFold(5), groups_series=groups_series, n_jobs=-1
    )
    
    candidates = {
        "STACK": stacker,
        "XGBoost": Pipeline([("pre", tree_pre), ("m", ttr(xgb.XGBRegressor(n_estimators=7000, learning_rate=0.01, max_depth=4, subsample=0.75, colsample_bytree=0.75, reg_lambda=3.0, objective="reg:squarederror", random_state=42, n_jobs=-1)))]),
        "BayesRidge": Pipeline([("pre", lin_pre), ("m", ttr(BayesianRidge(compute_score=True)))])
    }
    
    print("Running LOOCV (Leave-One-Group-Out) - Max Accuracy Strategy...")
    logo = LeaveOneGroupOut()
    oof_preds = {name: np.zeros_like(y) for name in candidates}
    
    for name, model in candidates.items():
        print(f"  LOOCV for {name}...")
        n_jobs_cv = 1 if name == "STACK" else -1
        pred = cross_val_predict(model, X_sel, y, cv=logo, groups=groups, n_jobs=n_jobs_cv)
        oof_preds[name] = pred
        
    print("Validating & Weighting...")
    stats = []
    for name, pred in oof_preds.items():
        rmse = np.sqrt(np.mean((y - pred)**2))
        stats.append((name, rmse))
    
    # Dynamic weighting based on LOOCV performance
    total_inv = sum(1/rmse for _, rmse in stats)
    weights = {name: (1/rmse)/total_inv for name, rmse in stats}
    print(f"Weights: {weights}")
    
    y_pred_final = np.zeros_like(y)
    for name, pred in oof_preds.items():
        y_pred_final += weights[name] * pred
        
    final_rmse = np.sqrt(np.mean((y - y_pred_final)**2))
    print(f"FINAL RMSE: {final_rmse/1e6:.2f}M")
    
    print("Updating Plots...")
    plot_pred_vs_actual(y, y_pred_final, "figures")
    plot_residual_analysis(y, y_pred_final, "figures")
    print("Done!")

if __name__ == "__main__":
    main()
