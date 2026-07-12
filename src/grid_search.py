"""
Hyperparameter Grid Search
===========================
Tests 8 combinations of augmentation and noise level to find optimal settings.

Grid:
- Augmentation: 5x, 10x, 15x
- Noise Level: 2.5%, 5.0%, 7.5%

Uses the best config: 4 derived features + Transformer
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# AUGMENTATION (inline to control noise level)
# ============================================================================

def augment_data_custom(X, y, num_augments=10, noise_level=0.05):
    """Data augmentation with configurable noise."""
    n_samples = X.shape[0]
    
    X_augmented = [X]  # Include original
    y_augmented = [y]
    
    for _ in range(num_augments):
        noise = np.random.normal(0, noise_level, X.shape)
        X_noisy = X + noise
        X_augmented.append(X_noisy)
        y_augmented.append(y)
    
    return np.concatenate(X_augmented, axis=0), np.concatenate(y_augmented, axis=0)


# ============================================================================
# FEATURE ENGINEERING (Best: 4 features)
# ============================================================================

def compute_4_features(X, phi_idx=16, perm_idx=17):
    """4 enhanced features."""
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

class SequenceTransformer(nn.Module):
    def __init__(self, d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1):
        super(SequenceTransformer, self).__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(d_input, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, 
            dim_feedforward=d_model*2, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 1)
        
    def forward(self, x):
        x = self.embedding(x)
        seq_len = x.size(1)
        x = x + self.pos_encoder[:, :seq_len, :]
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        x = self.fc(x)
        return x.squeeze(-1)


# ============================================================================
# LOOCV FOR SINGLE CONFIG
# ============================================================================

def run_loocv(X_enhanced, y_train, num_augments, noise_level):
    """Run LOOCV for a single configuration."""
    n_samples = X_enhanced.shape[0]
    predictions = []
    actuals = []
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        X_val = X_enhanced[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr_real = np.delete(X_enhanced, i, axis=0)
        y_tr_real = np.delete(y_train, i)
        
        X_tr_aug, y_tr_aug = augment_data_custom(X_tr_real, y_tr_real, 
                                                  num_augments=num_augments, 
                                                  noise_level=noise_level)
        
        X_tr = torch.FloatTensor(X_tr_aug).to(device)
        y_tr = torch.FloatTensor(y_tr_aug).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        for epoch in range(50):
            optimizer.zero_grad()
            output = model(X_tr)
            loss = criterion(output, y_tr)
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
    """Run grid search over augmentation and noise combinations."""
    
    # Define grid
    configs = [
        (5, 0.025),   # 5x, 2.5%
        (5, 0.05),    # 5x, 5%
        (5, 0.075),   # 5x, 7.5%
        (10, 0.025),  # 10x, 2.5%
        (10, 0.05),   # 10x, 5% (current best)
        (10, 0.075),  # 10x, 7.5%
        (15, 0.025),  # 15x, 2.5%
        (15, 0.05),   # 15x, 5%
    ]
    
    # Prepare features once
    X_enhanced = compute_4_features(X_train)
    print(f"Enhanced X shape: {X_enhanced.shape}")
    print(f"Device: {device}")
    print(f"\nRunning {len(configs)} configurations...\n")
    print("="*70)
    
    results = []
    
    for i, (num_aug, noise) in enumerate(configs, 1):
        print(f"\nConfig {i}/{len(configs)}: {num_aug}x augmentation, {noise*100:.1f}% noise")
        start_time = time.time()
        
        rmse, high_rmse = run_loocv(X_enhanced, y_train, num_aug, noise)
        
        elapsed = time.time() - start_time
        results.append({
            'config': i,
            'num_aug': num_aug,
            'noise': noise,
            'rmse': rmse,
            'high_rmse': high_rmse,
            'time': elapsed
        })
        
        print(f"  → RMSE: {rmse:.4f} | High RMSE: {high_rmse:.4f} | Time: {elapsed:.1f}s")
    
    # Print summary
    print("\n" + "="*70)
    print("GRID SEARCH RESULTS")
    print("="*70)
    print(f"\n{'Config':<8} {'Aug':<6} {'Noise':<8} {'RMSE':<10} {'High RMSE':<12} {'Time':<8}")
    print("-"*70)
    
    for r in sorted(results, key=lambda x: x['rmse']):
        print(f"{r['config']:<8} {r['num_aug']}x{'':<4} {r['noise']*100:.1f}%{'':<4} {r['rmse']:.4f}{'':<4} {r['high_rmse']:.4f}{'':<6} {r['time']:.1f}s")
    
    # Best config
    best = min(results, key=lambda x: x['rmse'])
    print("\n" + "="*70)
    print(f"🏆 BEST CONFIG: {best['num_aug']}x augmentation, {best['noise']*100:.1f}% noise")
    print(f"   RMSE: {best['rmse']:.4f}")
    print(f"   High Producer RMSE: {best['high_rmse']:.4f}")
    print("="*70)
    
    return results, best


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
    
    results, best = run_grid_search(X_train, y_train)
    
    print("\nGrid search complete!")
