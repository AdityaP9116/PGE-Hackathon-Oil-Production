"""
Grid Search for LSTM→Transformer Hybrid
=========================================
Tests combinations of:
- d_lstm: [24, 32, 48]
- d_model: [24, 32, 48]
- epochs: [50, 75]

Total: 18 configurations
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augmentation import augment_data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def compute_4_features(X, phi_idx=16, perm_idx=17):
    n_wells, n_depths, n_feats = X.shape
    new_features = np.zeros((n_wells, n_depths, 4))
    
    for i in range(n_wells):
        phi_values = X[i, :, phi_idx]
        perm_values = X[i, :, perm_idx]
        pay_mask = phi_values > 0
        net_pay_count = np.sum(pay_mask)
        net_pay_fraction = net_pay_count / n_depths
        
        if net_pay_count > 0:
            pay_zone_perm = np.mean(perm_values[pay_mask])
            pay_zone_phi = np.mean(phi_values[pay_mask])
        else:
            pay_zone_perm = np.mean(perm_values)
            pay_zone_phi = np.mean(phi_values)
        
        new_features[i, :, 0] = net_pay_count / n_depths
        new_features[i, :, 1] = net_pay_fraction
        new_features[i, :, 2] = pay_zone_perm
        new_features[i, :, 3] = pay_zone_phi
    
    return np.concatenate([X, new_features], axis=2)


# ============================================================================
# MODEL
# ============================================================================

class LSTMTransformer(nn.Module):
    def __init__(self, d_input, d_lstm=32, d_model=32, nhead=4, 
                 lstm_layers=1, transformer_layers=1, dropout=0.1):
        super(LSTMTransformer, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=d_input,
            hidden_size=d_lstm,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )
        
        self.lstm_to_transformer = nn.Linear(d_lstm * 2, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, 
            dim_feedforward=d_model*2, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 1)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        x = self.lstm_to_transformer(lstm_out)
        x = x + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)


# ============================================================================
# LOOCV FOR CONFIG
# ============================================================================

def run_loocv(X_enhanced, y_train, d_lstm, d_model, epochs):
    """Run LOOCV for a single configuration."""
    n_samples = X_enhanced.shape[0]
    predictions = []
    actuals = []
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        X_val = X_enhanced[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr = np.delete(X_enhanced, i, axis=0)
        y_tr = np.delete(y_train, i)
        
        X_tr_aug, y_tr_aug = augment_data(X_tr, y_tr, num_augments=5, noise_level=0.05)
        
        X_t = torch.FloatTensor(X_tr_aug).to(device)
        y_t = torch.FloatTensor(y_tr_aug).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        
        d_input = X_t.shape[2]
        model = LSTMTransformer(
            d_input=d_input, 
            d_lstm=d_lstm, 
            d_model=d_model, 
            nhead=4,
            lstm_layers=1, 
            transformer_layers=1, 
            dropout=0.1
        ).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = criterion(model(X_t), y_t)
            loss.backward()
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            pred = model(X_val_t).item()
        
        predictions.append(pred)
        actuals.append(y_val[0])
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    
    # High producer RMSE
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    high_rmse = np.sqrt(np.mean((predictions[high_mask] - actuals[high_mask]) ** 2)) if np.sum(high_mask) > 0 else 0
    
    return rmse, high_rmse


# ============================================================================
# GRID SEARCH
# ============================================================================

def run_grid_search(X_train, y_train):
    """Run grid search over hyperparameters."""
    
    # Grid parameters
    d_lstm_options = [24, 32, 48]
    d_model_options = [24, 32, 48]
    epochs_options = [50, 75]
    
    # Prepare data
    X_enhanced = compute_4_features(X_train)
    print(f"Enhanced shape: {X_enhanced.shape}")
    
    # Generate all configurations
    configs = []
    for d_lstm in d_lstm_options:
        for d_model in d_model_options:
            for epochs in epochs_options:
                configs.append({'d_lstm': d_lstm, 'd_model': d_model, 'epochs': epochs})
    
    print(f"\nRunning {len(configs)} configurations...")
    print("="*70)
    
    results = []
    
    for idx, config in enumerate(configs):
        start_time = time.time()
        
        rmse, high_rmse = run_loocv(
            X_enhanced, y_train, 
            config['d_lstm'], 
            config['d_model'], 
            config['epochs']
        )
        
        elapsed = time.time() - start_time
        
        results.append({
            **config,
            'rmse': rmse,
            'high_rmse': high_rmse,
            'time': elapsed
        })
        
        print(f"\nConfig {idx+1}/{len(configs)}: d_lstm={config['d_lstm']}, d_model={config['d_model']}, epochs={config['epochs']}")
        print(f"  → RMSE: {rmse:.4f} | High RMSE: {high_rmse:.4f} | Time: {elapsed:.1f}s")
    
    # Sort by RMSE
    results.sort(key=lambda x: x['rmse'])
    
    # Print summary
    print("\n" + "="*70)
    print("GRID SEARCH RESULTS (sorted by RMSE)")
    print("="*70)
    print(f"{'Rank':<6}{'d_lstm':<10}{'d_model':<10}{'epochs':<10}{'RMSE':<12}{'High RMSE':<12}{'Time':<10}")
    print("-"*70)
    
    for i, r in enumerate(results):
        print(f"{i+1:<6}{r['d_lstm']:<10}{r['d_model']:<10}{r['epochs']:<10}{r['rmse']:<12.4f}{r['high_rmse']:<12.4f}{r['time']:<10.1f}s")
    
    print("\n" + "="*70)
    best = results[0]
    print(f"🏆 BEST CONFIG: d_lstm={best['d_lstm']}, d_model={best['d_model']}, epochs={best['epochs']}")
    print(f"   RMSE: {best['rmse']:.4f}")
    print(f"   High Producer RMSE: {best['high_rmse']:.4f}")
    print("="*70)
    
    return results


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    
    print(f"Loaded X_train: {X_train.shape}")
    print(f"Loaded y_train: {y_train.shape}")
    print(f"Device: {device}")
    
    results = run_grid_search(X_train, y_train)
    
    print("\nGrid search complete!")
