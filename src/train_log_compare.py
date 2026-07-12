"""
LSTM-Transformer with Log1p Target (Direct Comparison with jarvis_v3.ipynb)
==============================================================================
Uses log1p(y) transformation to match the XGBoost approach from jarvis_v3.
This enables direct comparison of RMSE metrics.

Metrics computed:
- RMSE_log: RMSE in log space (comparable to jarvis_v3's 0.158)
- RMSE_oil: RMSE in barrel space after inverse transform
- R2_log: R² in log space
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augmentation import augment_data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# FEATURE ENGINEERING (same as before)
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
# LSTM → TRANSFORMER HYBRID MODEL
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
# TRAINING WITH LOG1P TRANSFORMATION
# ============================================================================

def train_loocv_log(X_train, y_train_raw_barrels):
    """
    LOOCV with log1p target transformation.
    
    Args:
        X_train: Feature sequences (n_wells, n_depths, n_features)
        y_train_raw_barrels: Raw cumulative oil in barrels (not scaled)
    
    Returns metrics comparable to jarvis_v3.ipynb
    """
    print(f"Starting LOOCV (LSTM→Transformer + log1p) on device: {device}")
    print("Target transformation: log1p(cumulative_oil)")
    
    # Apply log1p transformation to target
    y_log = np.log1p(y_train_raw_barrels)
    print(f"y_raw range: [{y_train_raw_barrels.min():.2e}, {y_train_raw_barrels.max():.2e}]")
    print(f"y_log range: [{y_log.min():.3f}, {y_log.max():.3f}]")
    
    X_enhanced = compute_4_features(X_train)
    print(f"Enhanced features: {X_enhanced.shape}")
    
    n_samples = X_enhanced.shape[0]
    predictions_log = []
    actuals_log = []
    actuals_raw = []
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        X_val = X_enhanced[i:i+1]
        y_val_log = y_log[i:i+1]
        y_val_raw = y_train_raw_barrels[i:i+1]
        
        X_tr = np.delete(X_enhanced, i, axis=0)
        y_tr_log = np.delete(y_log, i)
        
        # Augment in log space
        X_tr_aug, y_tr_aug = augment_data(X_tr, y_tr_log, num_augments=5, noise_level=0.05)
        
        X_t = torch.FloatTensor(X_tr_aug).to(device)
        y_t = torch.FloatTensor(y_tr_aug).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        
        d_input = X_t.shape[2]
        model = LSTMTransformer(
            d_input=d_input, 
            d_lstm=24, 
            d_model=24, 
            nhead=4,
            lstm_layers=1, 
            transformer_layers=1, 
            dropout=0.1
        ).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        for _ in range(50):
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
        actuals_raw.append(y_val_raw[0])
        
        if (i + 1) % 10 == 0:
            pred_raw = np.expm1(pred_log)
            print(f"Fold {i+1}/{n_samples} - Pred: {pred_raw/1e6:.2f}M BBL, Actual: {y_val_raw[0]/1e6:.2f}M BBL")
    
    predictions_log = np.array(predictions_log)
    actuals_log = np.array(actuals_log)
    actuals_raw = np.array(actuals_raw)
    predictions_raw = np.expm1(predictions_log)
    
    # Metrics in log space (comparable to jarvis_v3)
    rmse_log = np.sqrt(np.mean((predictions_log - actuals_log) ** 2))
    ss_res_log = np.sum((predictions_log - actuals_log) ** 2)
    ss_tot_log = np.sum((actuals_log - np.mean(actuals_log)) ** 2)
    r2_log = 1 - (ss_res_log / ss_tot_log)
    
    # Metrics in barrel space
    rmse_oil = np.sqrt(np.mean((predictions_raw - actuals_raw) ** 2))
    mae_oil = np.mean(np.abs(predictions_raw - actuals_raw))
    ss_res_oil = np.sum((predictions_raw - actuals_raw) ** 2)
    ss_tot_oil = np.sum((actuals_raw - np.mean(actuals_raw)) ** 2)
    r2_oil = 1 - (ss_res_oil / ss_tot_oil)
    
    print(f"\n{'='*70}")
    print("LSTM→Transformer with log1p Results")
    print(f"{'='*70}")
    print(f"\n--- Log Space Metrics (compare to jarvis_v3) ---")
    print(f"RMSE_log:  {rmse_log:.4f}  (jarvis_v3 XGBoost_Top20: 0.158)")
    print(f"R²_log:    {r2_log:.4f}  (jarvis_v3 XGBoost_Top20: 0.812)")
    print(f"\n--- Barrel Space Metrics ---")
    print(f"RMSE_oil:  {rmse_oil/1e6:.3f}M BBL  (jarvis_v3 XGBoost_Top20: 3.30M)")
    print(f"MAE_oil:   {mae_oil/1e6:.3f}M BBL  (jarvis_v3 XGBoost_Top20: 2.68M)")
    print(f"R²_oil:    {r2_oil:.4f}  (jarvis_v3 XGBoost_Top20: 0.785)")
    print(f"{'='*70}")
    
    # High producer analysis
    q75 = np.percentile(actuals_raw, 75)
    high_mask = actuals_raw > q75
    if np.sum(high_mask) > 0:
        high_rmse = np.sqrt(np.mean((predictions_raw[high_mask] - actuals_raw[high_mask]) ** 2))
        print(f"\nHigh Producer (>75th pct) RMSE: {high_rmse/1e6:.3f}M BBL")
    
    return {
        'predictions_log': predictions_log,
        'predictions_raw': predictions_raw,
        'actuals_log': actuals_log,
        'actuals_raw': actuals_raw,
        'rmse_log': rmse_log,
        'rmse_oil': rmse_oil,
        'r2_log': r2_log,
        'r2_oil': r2_oil,
        'mae_oil': mae_oil
    }


def get_raw_barrels(y_normalized, scaler_meta):
    """Convert normalized y back to raw barrels using scaler metadata."""
    scaler = scaler_meta['target_scaler']
    scale = scaler.scale_[0]
    mean = scaler.mean_[0]
    return y_normalized * scale + mean


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    
    print(f"Loaded X_train: {X_train.shape}")
    print(f"Loaded y_train (normalized): {y_train.shape}")
    
    # Convert normalized y back to raw barrels
    y_raw_barrels = get_raw_barrels(y_train, meta)
    print(f"y_raw_barrels range: [{y_raw_barrels.min()/1e6:.2f}M, {y_raw_barrels.max()/1e6:.2f}M]")
    
    # Run LOOCV with log1p transformation
    results = train_loocv_log(X_train, y_raw_barrels)
    
    # Summary comparison
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    print(f"{'Metric':<20} {'LSTM-Transformer':<20} {'jarvis_v3 XGBoost':<20}")
    print("-"*70)
    print(f"{'RMSE_log':<20} {results['rmse_log']:.4f}{'':<16} 0.158")
    print(f"{'R²_log':<20} {results['r2_log']:.4f}{'':<16} 0.812")
    print(f"{'RMSE_oil (M BBL)':<20} {results['rmse_oil']/1e6:.3f}{'':<17} 3.30")
    print(f"{'R²_oil':<20} {results['r2_oil']:.4f}{'':<16} 0.785")
    print("="*70)
    
    print("\nDone!")
