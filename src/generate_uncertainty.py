"""
Generate Uncertainty Realizations (100 per well)
Uses bootstrap resampling of the 1.95M model architecture
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.utils import resample
import logging
import sys
import os

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_STATE = 42
N_REALIZATIONS = 100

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
    """Prepare features WITH multi-scale spatial features (K=50 optimized)."""
    X_prod_base = aggregate_well_features(prod_logs)
    X_pre_base = aggregate_well_features(pre_logs)
    
    x_min, x_max, y_min, y_max = get_robust_sand_bounds(prod_logs)
    X_prod_sand = add_sand_features(X_prod_base, sand_map, x_min, x_max, y_min, y_max)
    X_pre_sand = add_sand_features(X_pre_base, sand_map, x_min, x_max, y_min, y_max)
    
    # Multi-scale spatial features (k=5, 10, 20, 50)
    X_prod_final, X_pre_final = add_spatial_knn_features(X_prod_sand, X_pre_sand)
    
    return X_prod_final, X_pre_final

def get_top_k_features(X, y, k=50):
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

def create_model():
    """Create the simplified model (XGBoost with tuned params)."""
    tree_pre = SimpleImputer(strategy="median")
    
    model = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(xgb.XGBRegressor(
            n_estimators=5000, learning_rate=0.01, max_depth=4,
            min_child_weight=10, subsample=0.75, colsample_bytree=0.75,
            reg_lambda=3.0, reg_alpha=0.1,
            objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1
        )))
    ])
    
    return model

def main():
    logger.info("="*60)
    logger.info("GENERATING UNCERTAINTY REALIZATIONS")
    logger.info("="*60)
    
    # 1. Load & Prepare Data
    logger.info("Loading data...")
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    X_prod, X_pre = prepare_features(prod_logs, pre_logs, sand_map)
    y_df = build_target(prod_hist)
    
    # Training data
    train_data = X_prod.merge(y_df, on="Well_ID", how="inner")
    X_train_full = train_data.drop(columns=["Well_ID", "y_3yr_cum_oil"])
    y_train_full = train_data["y_3yr_cum_oil"].values
    well_ids_train = train_data["Well_ID"].values
    
    # Pre-production wells for prediction
    well_ids_pre = X_pre["Well_ID"].values
    X_pre_features = X_pre.drop(columns=["Well_ID"])
    
    logger.info(f"Training wells: {len(X_train_full)}")
    logger.info(f"Pre-production wells: {len(X_pre_features)} (Wells {well_ids_pre})")
    
    # 2. Select Top 50 Features (same as 1.95M model)
    logger.info("Selecting Top-50 Features...")
    top_cols = get_top_k_features(X_train_full, y_train_full, k=50)
    X_train = X_train_full[top_cols]
    X_test = X_pre_features[top_cols]
    
    # 3. Train BEST model on ALL data (for Estimate column)
    logger.info("\nTraining BEST model on all data...")
    best_model = create_model()
    best_model.fit(X_train, y_train_full)
    
    estimates = best_model.predict(X_test)
    logger.info(f"Best Model Estimates: {estimates}")
    
    # 4. Generate 100 Bootstrap Realizations
    logger.info(f"\nGenerating {N_REALIZATIONS} bootstrap realizations...")
    
    realizations = np.zeros((len(X_test), N_REALIZATIONS))
    
    for i in range(N_REALIZATIONS):
        if (i + 1) % 10 == 0:
            logger.info(f"  Realization {i+1}/{N_REALIZATIONS}...")
        
        # Bootstrap sample (resample with replacement)
        np.random.seed(RANDOM_STATE + i)
        indices = np.random.choice(len(X_train), size=len(X_train), replace=True)
        X_boot = X_train.iloc[indices]
        y_boot = y_train_full[indices]
        
        # Train model on bootstrap sample
        model = create_model()
        model.fit(X_boot, y_boot)
        
        # Predict for pre-production wells
        preds = model.predict(X_test)
        realizations[:, i] = preds
    
    # 5. Create solution DataFrame
    logger.info("\nCreating solution.csv...")
    
    solution = pd.DataFrame()
    solution["Well_ID"] = well_ids_pre.astype(float)
    solution["Estimate"] = estimates
    
    for i in range(N_REALIZATIONS):
        solution[f"Realization_{i}"] = realizations[:, i]
    
    # 6. Save to solution.csv
    output_path = os.path.join(os.path.dirname(__file__), "..", "solution.csv")
    solution.to_csv(output_path, index=False)
    
    logger.info(f"\nSaved solution to: {output_path}")
    logger.info(f"Shape: {solution.shape}")
    
    # 7. Summary Statistics
    logger.info("\n" + "="*60)
    logger.info("SUMMARY")
    logger.info("="*60)
    
    for i, well_id in enumerate(well_ids_pre):
        est = estimates[i]
        real_mean = realizations[i].mean()
        real_std = realizations[i].std()
        real_min = realizations[i].min()
        real_max = realizations[i].max()
        logger.info(f"Well {int(well_id)}: Estimate={est/1e6:.2f}M, "
                    f"Realizations: Mean={real_mean/1e6:.2f}M, Std={real_std/1e6:.2f}M, "
                    f"Range=[{real_min/1e6:.2f}M - {real_max/1e6:.2f}M]")

if __name__ == "__main__":
    main()
