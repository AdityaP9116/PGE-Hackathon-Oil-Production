
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_validate
from sklearn.metrics import mean_squared_error
import logging
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.feature_engineering_ensemble import aggregate_well_features, add_sand_features, add_spatial_knn_features
from src.train_stability_ensemble import load_data, build_target, get_robust_sand_bounds, prepare_features, ttr

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_STATE = 42

def get_feature_importances(X, y):
    """Train a base XGBoost model to get feature importance ranking."""
    logger.info("Training base XGBoost for feature importance...")
    # constant simple imputation for importance check
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    
    model = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_imp, y)
    
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    return importances

def evaluate_ensemble(X, y, groups):
    """Evaluate the full 3-model stability ensemble on a given feature set."""
    
    # Define Models
    tree_pre = SimpleImputer(strategy="median")
    lin_pre = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    
    models = {
        "XGBoost": Pipeline([
            ("pre", tree_pre),
            ("m", ttr(xgb.XGBRegressor(
                n_estimators=4000, # Reduced slightly for speed during search
                learning_rate=0.01,
                max_depth=4,
                min_child_weight=10,
                subsample=0.75,
                colsample_bytree=0.75,
                reg_lambda=3.0,
                reg_alpha=0.2,
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )))
        ]),
        "ET": Pipeline([
            ("pre", tree_pre),
            ("m", ttr(ExtraTreesRegressor(
                n_estimators=1000,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )))
        ]),
        "BayesRidge": Pipeline([
            ("pre", lin_pre),
            ("m", ttr(BayesianRidge()))
        ])
    }
    
    gkf = GroupKFold(n_splits=5)
    st_stats = []
    
    # 1. Calculate Weights
    for name, mdl in models.items():
        scores = cross_validate(
            mdl, X, y, cv=gkf, groups=groups,
            scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        rmses = -scores["test_score"]
        st_stats.append({
            "model": name, 
            "rmse_mean": np.mean(rmses), 
            "rmse_std": np.std(rmses)
        })
        
    st_df = pd.DataFrame(st_stats)
    st_df["w_raw"] = 1.0 / (st_df["rmse_mean"] + st_df["rmse_std"] + 1e-9)
    st_df["weight"] = st_df["w_raw"] / st_df["w_raw"].sum()
    
    # 2. OOF Ensemble
    oof_ens = np.zeros_like(y, dtype=float)
    for _, r in st_df.iterrows():
        name = r["model"]
        weight = r["weight"]
        mdl = models[name]
        pred = cross_val_predict(mdl, X, y, cv=gkf, groups=groups, n_jobs=-1)
        oof_ens += weight * pred
        
    final_rmse = np.sqrt(mean_squared_error(y, oof_ens))
    return final_rmse

def main():
    # 1. Load & Prepare Data
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    X_prod, _ = prepare_features(prod_logs, pre_logs, sand_map)
    y_df = build_target(prod_hist)
    data = X_prod.merge(y_df, on="Well_ID", how="inner")
    
    X = data.drop(columns=["Well_ID", "y_3yr_cum_oil"])
    y = data["y_3yr_cum_oil"].values
    groups = data["Well_ID"].values
    
    logger.info(f"Total Features: {X.shape[1]}")
    
    # 2. Feature Ranking
    importances = get_feature_importances(X, y)
    logger.info("Top 10 Features:")
    print(importances.head(10))
    
    # 3. Grid Search (Top-K Sweep)
    k_values = [10, 20, 30, 40, 50, 75, len(X.columns)]
    results = []
    
    for k in k_values:
        if k > len(X.columns):
            k = len(X.columns)
            
        top_k_cols = importances.head(k).index.tolist()
        logger.info(f"\nEvaluating Top-{k} Features...")
        
        rmse = evaluate_ensemble(X[top_k_cols], y, groups)
        logger.info(f"Top-{k} Ensemble RMSE: {rmse:.0f}")
        
        results.append({"K": k, "RMSE": rmse})
        
    # 4. Report Best
    res_df = pd.DataFrame(results).sort_values("RMSE")
    print("\n--- Grid Search Results ---")
    print(res_df)
    
    best_k = res_df.iloc[0]["K"]
    best_rmse = res_df.iloc[0]["RMSE"]
    logger.info(f"\nBest Configuration: Top-{best_k} Features with RMSE {best_rmse:.0f}")

if __name__ == "__main__":
    main()
