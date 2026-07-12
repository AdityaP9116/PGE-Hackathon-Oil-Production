import numpy as np
import pickle
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import os

def flatten_sequences(X_3d):
    """
    Converts 3D tensor (N, Seq, Features) to 2D (N, Aggregated_Features).
    Computes: mean, std, min, max, median for each feature across the sequence.
    """
    n_samples, n_steps, n_features = X_3d.shape
    
    # Compute stats
    means = np.mean(X_3d, axis=1)      # (N, Features)
    stds = np.std(X_3d, axis=1)        # (N, Features)
    mins = np.min(X_3d, axis=1)        # (N, Features)
    maxs = np.max(X_3d, axis=1)        # (N, Features)
    medians = np.median(X_3d, axis=1)  # (N, Features)
    
    # Also add range and skewness-like features
    ranges = maxs - mins
    # First-last difference (trend indicator)
    first_last_diff = X_3d[:, -1, :] - X_3d[:, 0, :]
    
    # Concatenate all
    X_flat = np.concatenate([means, stds, mins, maxs, medians, ranges, first_last_diff], axis=1)
    
    print(f"Flattened shape: {X_flat.shape} (from {X_3d.shape})")
    return X_flat

def train_xgboost_loocv(X_train, y_train):
    """
    Train XGBoost with Leave-One-Out Cross Validation.
    Uses GridSearchCV for hyperparameter tuning on a subset.
    """
    print("Flattening 3D sequences to 2D features...")
    X_flat = flatten_sequences(X_train)
    
    print("Running LOOCV for XGBoost...")
    loo = LeaveOneOut()
    predictions = []
    actuals = []
    
    # Define XGBoost parameters
    # We'll tune on the full training set first, then use those params in LOOCV
    print("Tuning hyperparameters with GridSearchCV...")
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'reg_alpha': [0, 0.1, 1.0],
        'reg_lambda': [1.0, 2.0]
    }
    
    # Use a smaller grid for speed
    param_grid_small = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8],
        'colsample_bytree': [0.8],
        'reg_alpha': [0.1],
        'reg_lambda': [1.0]
    }
    
    base_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
    
    # Quick grid search on all data to find best params (then use in LOOCV)
    grid_search = GridSearchCV(
        base_model, 
        param_grid_small, 
        cv=5,  # 5-fold CV for speed
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_flat, y_train)
    
    best_params = grid_search.best_params_
    print(f"Best XGBoost params: {best_params}")
    print(f"Best CV Score (neg MSE): {grid_search.best_score_:.4f}")
    
    # Now run LOOCV with best params
    print("\nRunning LOOCV with best parameters...")
    for i, (train_idx, val_idx) in enumerate(loo.split(X_flat)):
        X_tr, X_val = X_flat[train_idx], X_flat[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        model = xgb.XGBRegressor(**best_params, objective='reg:squarederror', random_state=42)
        model.fit(X_tr, y_tr, verbose=False)
        
        pred = model.predict(X_val)[0]
        predictions.append(pred)
        actuals.append(y_val[0])
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/71 - Pred: {pred:.2f}, Actual: {y_val[0]:.2f}")
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    print(f"\nXGBoost LOOCV RMSE: {rmse:.4f}")
    
    return rmse, best_params, predictions, actuals

def train_final_xgboost(X_train, y_train, best_params):
    """
    Train final XGBoost model on all data.
    """
    print("\nTraining final XGBoost model on all data...")
    X_flat = flatten_sequences(X_train)
    
    model = xgb.XGBRegressor(**best_params, objective='reg:squarederror', random_state=42)
    model.fit(X_flat, y_train, verbose=True)
    
    # Save model
    os.makedirs("models", exist_ok=True)
    model.save_model("models/xgboost_model.json")
    print("Saved models/xgboost_model.json")
    
    return model

if __name__ == "__main__":
    # Load data
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    print(f"Loaded X_train: {X_train.shape}")
    print(f"Loaded y_train: {y_train.shape}")
    
    # Run LOOCV
    rmse, best_params, preds, acts = train_xgboost_loocv(X_train, y_train)
    
    # Train final model
    train_final_xgboost(X_train, y_train, best_params)
    
    # Save best params for ensemble later
    with open("models/xgboost_params.pkl", "wb") as f:
        pickle.dump(best_params, f)
    print("Saved models/xgboost_params.pkl")
