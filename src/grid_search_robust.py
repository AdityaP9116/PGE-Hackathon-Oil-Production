"""
Robust Grid Search with Multi-Seed LOOCV + Log1p Target
=========================================================
- Runs each config with 3 seeds to get reliable average
- Uses log1p(y) target transformation like jarvis_v3.ipynb XGBoost
- Reports RMSE in both log space AND barrel space for direct comparison

This matches the XGBoost evaluation methodology exactly.
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augmentation import augment_data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def run_loocv_log(X_enhanced, y_log, y_raw, d_lstm, d_model, epochs, seed):
    """
    Run LOOCV with log1p target transformation.
    
    Returns RMSE in log space AND barrel space (like XGBoost).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    n_samples = X_enhanced.shape[0]
    predictions_log = []
    actuals_log = []
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        X_val = X_enhanced[i:i+1]
        y_val_log = y_log[i:i+1]
        
        X_tr = np.delete(X_enhanced, i, axis=0)
        y_tr_log = np.delete(y_log, i)
        
        # Augment in LOG space
        X_tr_aug, y_tr_aug = augment_data(X_tr, y_tr_log, num_augments=5, noise_level=0.05)
        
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
            output = model(X_t)
            loss = criterion(output, y_t)
            loss.backward()
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            pred_log = model(X_val_t).item()
        
        predictions_log.append(pred_log)
        actuals_log.append(y_val_log[0])
    
    predictions_log = np.array(predictions_log)
    actuals_log = np.array(actuals_log)
    
    # Convert back to barrel space
    predictions_raw = np.expm1(predictions_log)
    actuals_raw = y_raw  # Already in barrel space
    
    # RMSE in log space (comparable to XGBoost's RMSE_log)
    rmse_log = np.sqrt(np.mean((predictions_log - actuals_log) ** 2))
    
    # RMSE in barrel space (comparable to XGBoost's RMSE_oil)
    rmse_oil = np.sqrt(np.mean((predictions_raw - actuals_raw) ** 2))
    
    # R² in log space
    ss_res = np.sum((predictions_log - actuals_log) ** 2)
    ss_tot = np.sum((actuals_log - np.mean(actuals_log)) ** 2)
    r2_log = 1 - (ss_res / ss_tot)
    
    return rmse_log, rmse_oil, r2_log, predictions_log


if __name__ == "__main__":
    # Load data
    X_train = np.load("X_train.npy")
    y_train_normalized = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    
    print(f"Device: {device}")
    print(f"Loaded X_train: {X_train.shape}")
    
    # Convert normalized y back to raw barrels
    scaler = meta['target_scaler']
    y_raw = y_train_normalized * scaler.scale_[0] + scaler.mean_[0]
    
    # Apply log1p transformation (like XGBoost)
    y_log = np.log1p(y_raw)
    
    print(f"y_raw range: [{y_raw.min()/1e6:.2f}M, {y_raw.max()/1e6:.2f}M] BBL")
    print(f"y_log range: [{y_log.min():.3f}, {y_log.max():.3f}]")
    
    # Enhance features
    X_enhanced = compute_4_features(X_train)
    print(f"Enhanced: {X_enhanced.shape}")
    
    # Grid search parameters
    d_lstm_values = [24, 32, 48]
    d_model_values = [24, 32, 48]
    epochs_values = [50, 75]
    seeds = [42, 123, 456]  # 3 seeds per config
    
    configs = []
    for d_lstm in d_lstm_values:
        for d_model in d_model_values:
            for epochs in epochs_values:
                configs.append({'d_lstm': d_lstm, 'd_model': d_model, 'epochs': epochs})
    
    print(f"\nRunning {len(configs)} configs × {len(seeds)} seeds = {len(configs) * len(seeds)} total runs")
    print("="*80)
    
    results = []
    
    for i, cfg in enumerate(configs):
        d_lstm = cfg['d_lstm']
        d_model = cfg['d_model']
        epochs = cfg['epochs']
        
        seed_results = []
        start = time.time()
        
        for seed in seeds:
            rmse_log, rmse_oil, r2_log, _ = run_loocv_log(
                X_enhanced, y_log, y_raw, d_lstm, d_model, epochs, seed
            )
            seed_results.append({
                'rmse_log': rmse_log,
                'rmse_oil': rmse_oil,
                'r2_log': r2_log
            })
        
        elapsed = time.time() - start
        
        # Average across seeds
        avg_rmse_log = np.mean([r['rmse_log'] for r in seed_results])
        std_rmse_log = np.std([r['rmse_log'] for r in seed_results])
        avg_rmse_oil = np.mean([r['rmse_oil'] for r in seed_results])
        avg_r2_log = np.mean([r['r2_log'] for r in seed_results])
        
        results.append({
            'd_lstm': d_lstm,
            'd_model': d_model,
            'epochs': epochs,
            'rmse_log_mean': avg_rmse_log,
            'rmse_log_std': std_rmse_log,
            'rmse_oil_mean': avg_rmse_oil,
            'r2_log_mean': avg_r2_log,
            'time': elapsed
        })
        
        print(f"Config {i+1}/{len(configs)}: d_lstm={d_lstm}, d_model={d_model}, epochs={epochs}")
        print(f"  RMSE_log: {avg_rmse_log:.4f} ± {std_rmse_log:.4f}")
        print(f"  RMSE_oil: {avg_rmse_oil/1e6:.2f}M BBL")
        print(f"  R²_log:   {avg_r2_log:.4f}")
        print(f"  Time: {elapsed:.1f}s")
        print()
    
    # Sort by average RMSE_log
    results_sorted = sorted(results, key=lambda x: x['rmse_log_mean'])
    
    print("\n" + "="*80)
    print("GRID SEARCH RESULTS (sorted by RMSE_log mean)")
    print("="*80)
    print(f"{'Rank':<6}{'d_lstm':<10}{'d_model':<10}{'epochs':<10}{'RMSE_log':<20}{'RMSE_oil (M)':<15}{'R²_log':<10}")
    print("-"*80)
    
    for i, r in enumerate(results_sorted):
        rmse_log_str = f"{r['rmse_log_mean']:.4f} ± {r['rmse_log_std']:.4f}"
        print(f"{i+1:<6}{r['d_lstm']:<10}{r['d_model']:<10}{r['epochs']:<10}{rmse_log_str:<20}{r['rmse_oil_mean']/1e6:<15.2f}{r['r2_log_mean']:<10.4f}")
    
    best = results_sorted[0]
    print("\n" + "="*80)
    print("🏆 BEST CONFIG (robust - averaged across 3 seeds)")
    print("="*80)
    print(f"   d_lstm:   {best['d_lstm']}")
    print(f"   d_model:  {best['d_model']}")
    print(f"   epochs:   {best['epochs']}")
    print(f"   RMSE_log: {best['rmse_log_mean']:.4f} ± {best['rmse_log_std']:.4f}")
    print(f"   RMSE_oil: {best['rmse_oil_mean']/1e6:.2f}M BBL")
    print(f"   R²_log:   {best['r2_log_mean']:.4f}")
    print()
    print("COMPARISON with jarvis_v3 XGBoost_Top20:")
    print(f"   XGBoost RMSE_log: 0.158")
    print(f"   XGBoost RMSE_oil: 3.30M BBL")
    print(f"   XGBoost R²_log:   0.812")
    print("="*80)
