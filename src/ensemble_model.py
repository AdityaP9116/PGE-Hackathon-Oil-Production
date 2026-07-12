import torch
import torch.nn as nn
import numpy as np
import pickle
import xgboost as xgb
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error
import os
import sys

sys.path.append(os.getcwd())

# Import Transformer model
from src.model_training import SequenceTransformer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def flatten_sequences(X_3d):
    """Flatten 3D to 2D for XGBoost."""
    means = np.mean(X_3d, axis=1)
    stds = np.std(X_3d, axis=1)
    mins = np.min(X_3d, axis=1)
    maxs = np.max(X_3d, axis=1)
    medians = np.median(X_3d, axis=1)
    ranges = maxs - mins
    first_last_diff = X_3d[:, -1, :] - X_3d[:, 0, :]
    return np.concatenate([means, stds, mins, maxs, medians, ranges, first_last_diff], axis=1)

def ensemble_loocv(X_train, y_train, transformer_weight=0.5):
    """
    Run LOOCV with ensemble of Transformer + XGBoost.
    """
    print(f"Running Ensemble LOOCV (Transformer weight: {transformer_weight})")
    print(f"Device: {device}")
    
    X_flat = flatten_sequences(X_train)
    
    # XGBoost best params (from GridSearchCV)
    xgb_params = {
        'n_estimators': 200,
        'max_depth': 5,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0
    }
    
    loo = LeaveOneOut()
    n_samples = len(X_train)
    
    transformer_preds = []
    xgboost_preds = []
    ensemble_preds = []
    actuals = []
    
    for i, (train_idx, val_idx) in enumerate(loo.split(X_train)):
        # Split data
        X_tr_3d = X_train[train_idx]
        X_val_3d = X_train[val_idx]
        y_tr = y_train[train_idx]
        y_val = y_train[val_idx]
        
        X_tr_flat = X_flat[train_idx]
        X_val_flat = X_flat[val_idx]
        
        # Train Transformer
        X_tr_t = torch.FloatTensor(X_tr_3d).to(device)
        y_tr_t = torch.FloatTensor(y_tr).to(device)
        X_val_t = torch.FloatTensor(X_val_3d).to(device)
        
        d_input = X_tr_t.shape[2]
        transformer = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
        optimizer = torch.optim.Adam(transformer.parameters(), lr=0.001)
        
        transformer.train()
        for epoch in range(100):  # Quick training per fold
            optimizer.zero_grad()
            output = transformer(X_tr_t)
            loss = nn.MSELoss()(output, y_tr_t)
            loss.backward()
            optimizer.step()
        
        transformer.eval()
        with torch.no_grad():
            t_pred = transformer(X_val_t).item()
        
        # Train XGBoost
        xgb_model = xgb.XGBRegressor(**xgb_params, objective='reg:squarederror', random_state=42, verbosity=0)
        xgb_model.fit(X_tr_flat, y_tr)
        xgb_pred = xgb_model.predict(X_val_flat)[0]
        
        # Ensemble
        ens_pred = transformer_weight * t_pred + (1 - transformer_weight) * xgb_pred
        
        transformer_preds.append(t_pred)
        xgboost_preds.append(xgb_pred)
        ensemble_preds.append(ens_pred)
        actuals.append(y_val[0])
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - T: {t_pred:.2f}, XGB: {xgb_pred:.2f}, Ens: {ens_pred:.2f}, Actual: {y_val[0]:.2f}")
    
    # Calculate RMSEs
    t_rmse = np.sqrt(mean_squared_error(actuals, transformer_preds))
    xgb_rmse = np.sqrt(mean_squared_error(actuals, xgboost_preds))
    ens_rmse = np.sqrt(mean_squared_error(actuals, ensemble_preds))
    
    print(f"\n{'='*50}")
    print(f"Transformer RMSE: {t_rmse:.4f}")
    print(f"XGBoost RMSE:     {xgb_rmse:.4f}")
    print(f"Ensemble RMSE:    {ens_rmse:.4f}")
    print(f"{'='*50}")
    
    return ens_rmse, t_rmse, xgb_rmse

def find_optimal_weight(X_train, y_train):
    """Try different ensemble weights to find optimal."""
    print("\nSearching for optimal ensemble weight...")
    
    best_rmse = float('inf')
    best_weight = 0.5
    
    for weight in [0.3, 0.4, 0.5, 0.6, 0.7]:
        print(f"\nTrying weight={weight}...")
        ens_rmse, _, _ = ensemble_loocv(X_train, y_train, transformer_weight=weight)
        if ens_rmse < best_rmse:
            best_rmse = ens_rmse
            best_weight = weight
    
    print(f"\n{'='*50}")
    print(f"BEST WEIGHT: {best_weight}")
    print(f"BEST ENSEMBLE RMSE: {best_rmse:.4f}")
    print(f"{'='*50}")
    
    return best_weight, best_rmse

if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    print(f"Loaded X_train: {X_train.shape}")
    print(f"Loaded y_train: {y_train.shape}")
    
    # Run with default 0.5 weight first
    ensemble_loocv(X_train, y_train, transformer_weight=0.5)
