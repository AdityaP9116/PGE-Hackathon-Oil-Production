
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor

# Setup logging
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_STATE = 42

# Add src to path
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.feature_engineering_ensemble import aggregate_well_features, add_sand_features, add_spatial_knn_features
from src.train_stability_ensemble import load_data, build_target, get_robust_sand_bounds, prepare_features, ttr

def get_top_k_features(X, y, k=30):
    """Select top K features using base XGBoost importance."""
    logger.info(f"Selecting Top-{k} features...")
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    
    ranker = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    ranker.fit(X_imp, y)
    
    importances = pd.Series(ranker.feature_importances_, index=X.columns).sort_values(ascending=False)
    return importances.head(k).index.tolist()

def tune_xgboost(X, y, groups):
    """Tune XGBoost hyperparameters using GridSearchCV."""
    logger.info("\n--- Tuning XGBoost (Grid Search) ---")
    
    pipeline = Pipeline([
        ("pre", SimpleImputer(strategy="median")),
        ("m", xgb.XGBRegressor(objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1))
    ])
    
    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )
    
    # Thorough Grid
    param_grid = {
        "regressor__m__n_estimators": [5000, 7000],
        "regressor__m__learning_rate": [0.005, 0.01],
        "regressor__m__max_depth": [3, 4, 5],
        "regressor__m__min_child_weight": [10], # Fixed based on prior knowledge to save time
        "regressor__m__subsample": [0.75],      # Fixed
        "regressor__m__colsample_bytree": [0.75], # Fixed
        "regressor__m__reg_alpha": [0.1, 0.5],
        "regressor__m__reg_lambda": [3.0, 5.0]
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
    
    search.fit(X, y, groups=groups)
    
    logger.info(f"Best XGBoost RMSE: {-search.best_score_:.2f}")
    logger.info(f"Best XGBoost Params: {search.best_params_}")
    return search.best_params_

def tune_extratrees(X, y, groups):
    """Tune ExtraTrees hyperparameters using GridSearchCV."""
    logger.info("\n--- Tuning ExtraTrees (Grid Search) ---")
    
    pipeline = Pipeline([
        ("pre", SimpleImputer(strategy="median")),
        ("m", ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1))
    ])
    
    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )
    
    # Thorough Grid
    param_grid = {
        "regressor__m__n_estimators": [1000, 1500, 2000],
        "regressor__m__max_depth": [None, 20],
        "regressor__m__min_samples_split": [2, 5],
        "regressor__m__min_samples_leaf": [1, 2],
        "regressor__m__max_features": ["sqrt", 0.5]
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
    
    search.fit(X, y, groups=groups)
    
    logger.info(f"Best ExtraTrees RMSE: {-search.best_score_:.2f}")
    logger.info(f"Best ExtraTrees Params: {search.best_params_}")
    return search.best_params_

def main():
    # 1. Load & Prepare
    prod_logs, pre_logs, prod_hist, sand_map = load_data()
    X_prod, _ = prepare_features(prod_logs, pre_logs, sand_map)
    y_df = build_target(prod_hist)
    data = X_prod.merge(y_df, on="Well_ID", how="inner")
    
    X = data.drop(columns=["Well_ID", "y_3yr_cum_oil"])
    y = data["y_3yr_cum_oil"].values
    groups = data["Well_ID"].values
    
    # 2. Select Top-30 Features (Optimization Winner)
    top_cols = get_top_k_features(X, y, k=30)
    logger.info(f"Using Top-30 Features: {top_cols}")
    X_tuned = X[top_cols]
    
    # 3. Tuning
    best_xgb_params = tune_xgboost(X_tuned, y, groups)
    best_et_params = tune_extratrees(X_tuned, y, groups)
    
    # 4. Save best params to text file for easy copy-paste
    with open("best_hyperparameters.txt", "w") as f:
        f.write("XGBoost Params:\n")
        f.write(str(best_xgb_params) + "\n\n")
        f.write("ExtraTrees Params:\n")
        f.write(str(best_et_params) + "\n")
        
    logger.info("Saved best parameters to best_hyperparameters.txt")

if __name__ == "__main__":
    main()
