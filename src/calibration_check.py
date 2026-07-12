"""
Uncertainty Calibration Check
Tests if our bootstrap realizations properly capture the true values
using leave-one-out cross-validation on training data
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import LeaveOneOut
import logging
import sys
import os

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_STATE = 42
N_REALIZATIONS = 50  # Reduced for speed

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
    return prod_logs.X.min(), prod_logs.X.max(), prod_logs.Y.min(), prod_logs.Y.max()

def prepare_features(prod_logs, pre_logs, sand_map):
    X_prod_base = aggregate_well_features(prod_logs)
    X_pre_base = aggregate_well_features(pre_logs)
    
    x_min, x_max, y_min, y_max = get_robust_sand_bounds(prod_logs)
    X_prod_sand = add_sand_features(X_prod_base, sand_map, x_min, x_max, y_min, y_max)
    X_pre_sand = add_sand_features(X_pre_base, sand_map, x_min, x_max, y_min, y_max)
    
    X_prod_final, X_pre_final = add_spatial_knn_features(X_prod_sand, X_pre_sand)
    
    return X_prod_final, X_pre_final

def get_top_k_features(X, y, k=50):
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

def create_model():
    return Pipeline([
        ("pre", SimpleImputer(strategy="median")),
        ("m", ttr(xgb.XGBRegressor(
            n_estimators=2000, learning_rate=0.01, max_depth=4,
            min_child_weight=10, subsample=0.75, colsample_bytree=0.75,
            reg_lambda=3.0, reg_alpha=0.1,
            objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1
        )))
    ])

def main():
    logger.info("="*60)
    logger.info("UNCERTAINTY CALIBRATION CHECK")
    logger.info("="*60)
    
    # 1. Load & Prepare Data
    logger.info("Loading data...")
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    X_prod, _ = prepare_features(prod_logs, pre_logs, sand_map)
    y_df = build_target(prod_hist)
    
    train_data = X_prod.merge(y_df, on="Well_ID", how="inner")
    X_full = train_data.drop(columns=["Well_ID", "y_3yr_cum_oil"])
    y_full = train_data["y_3yr_cum_oil"].values
    well_ids = train_data["Well_ID"].values
    
    # 2. Select Top 50 Features
    logger.info("Selecting Top-50 Features...")
    top_cols = get_top_k_features(X_full, y_full, k=50)
    X = X_full[top_cols].values
    
    # 3. Leave-One-Out Calibration (Parallelized)
    logger.info(f"\nRunning Leave-One-Out calibration ({len(y_full)} wells) in PARALLEL...")
    
    from joblib import Parallel, delayed
    from sklearn.model_selection import LeaveOneOut
    
    loo = LeaveOneOut()
    
    def process_well(i, train_idx, test_idx):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_full[train_idx], y_full[test_idx]
        
        # Generate bootstrap realizations
        realizations = []
        for r in range(N_REALIZATIONS):
            np.random.seed(RANDOM_STATE + r + i*1000) # Ensure diverse seeds
            boot_idx = np.random.choice(len(X_train), size=len(X_train), replace=True)
            X_boot = X_train[boot_idx]
            y_boot = y_train[boot_idx]
            
            model = create_model()
            model.fit(X_boot, y_boot)
            pred = model.predict(X_test)[0]
            realizations.append(pred)
        
        realizations = np.array(realizations)
        true_val = y_test[0]
        
        r_min, r_max = realizations.min(), realizations.max()
        r_mean, r_std = realizations.mean(), realizations.std()
        r_p10, r_p90 = np.percentile(realizations, [10, 90])
        
        in_range = (true_val >= r_min and true_val <= r_max)
        in_p10_p90 = (true_val >= r_p10 and true_val <= r_p90)
        
        return {
            "well_id": well_ids[test_idx[0]],
            "true_val": true_val,
            "pred_mean": r_mean,
            "pred_std": r_std,
            "pred_min": r_min,
            "pred_max": r_max,
            "pred_p10": r_p10,
            "pred_p90": r_p90,
            "in_full_range": in_range,
            "in_80_ci": in_p10_p90
        }

    results = Parallel(n_jobs=-1, verbose=10)(
        delayed(process_well)(i, train_idx, test_idx)
        for i, (train_idx, test_idx) in enumerate(loo.split(X))
    )
    
    # 4. Summary Statistics
    results_df = pd.DataFrame(results)
    
    logger.info("\n" + "="*60)
    logger.info("CALIBRATION RESULTS")
    logger.info("="*60)
    
    coverage_full = results_df["in_full_range"].mean() * 100
    coverage_80 = results_df["in_80_ci"].mean() * 100
    
    logger.info(f"\nCoverage Metrics:")
    logger.info(f"  - True value in FULL range: {coverage_full:.1f}%")
    logger.info(f"  - True value in 80% CI (P10-P90): {coverage_80:.1f}%")
    
    # RMSE of mean predictions
    rmse = np.sqrt(np.mean((results_df["true_val"] - results_df["pred_mean"])**2))
    logger.info(f"\nRMSE of mean predictions: {rmse:,.0f}")
    
    # Interval width
    avg_width = (results_df["pred_max"] - results_df["pred_min"]).mean()
    logger.info(f"Average interval width: {avg_width/1e6:.2f}M")
    
    # Detail per well
    logger.info("\nPer-Well Results:")
    for _, row in results_df.iterrows():
        status = "✓" if row["in_full_range"] else "✗"
        logger.info(f"  Well {int(row['well_id'])}: True={row['true_val']/1e6:.1f}M, "
                    f"Range=[{row['pred_min']/1e6:.1f}M - {row['pred_max']/1e6:.1f}M] {status}")
    
    # Save results
    results_df.to_csv("calibration_results.csv", index=False)
    logger.info("\nSaved detailed results to calibration_results.csv")
    
    # Final verdict
    logger.info("\n" + "="*60)
    if coverage_full >= 80:
        logger.info("✅ CALIBRATION: GOOD - Uncertainty captures true values well!")
    elif coverage_full >= 60:
        logger.info("⚠️ CALIBRATION: ACCEPTABLE - Uncertainty slightly underestimates")
    else:
        logger.info("❌ CALIBRATION: POOR - Uncertainty is too narrow")
    logger.info("="*60)

if __name__ == "__main__":
    main()
