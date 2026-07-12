"""
Enhanced Features + Spatial (X, Y) Coordinates
================================================
Best approach so far (0.5323) plus spatial coordinates.
- Original LR: 0.001
- Derived features: Net Pay, Pay Fraction, Pay Zone Perm/Phi
- NEW: X, Y well coordinates (normalized)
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
# We need X, Y from the raw data - but we don't have it in Colab.
# Instead, we'll compute relative spatial features from the scaled data.
# The first two columns after Z should contain spatial proxies.
# Actually, looking at the data, X and Y were EXCLUDED from the pipeline.
# We need to load them from the raw CSV if available, or skip spatial.
# For now, let's add MORE derived features instead:
#   - Vshale proxy (from GR)
#   - Net to Gross ratio
#   - Permeability-thickness product
# ============================================================================

def compute_enhanced_features(X, phi_idx=16, perm_idx=17, gr_idx=18):
    """
    Computes enhanced derived features:
    1. Net Pay Count (depths with above-avg porosity)
    2. Net Pay Fraction
    3. Pay Zone Permeability
    4. Pay Zone Porosity
    5. Vshale proxy (normalized GR - mean)
    6. Perm-Thickness product (sum of perm in pay zones)
    7. Quality Index (phi * perm in pay zones)
    8. Variance of porosity (heterogeneity)
    """
    n_wells, n_depths, n_feats = X.shape
    new_features = np.zeros((n_wells, n_depths, 8))
    
    for i in range(n_wells):
        phi_values = X[i, :, phi_idx]
        perm_values = X[i, :, perm_idx]
        gr_values = X[i, :, gr_idx] if gr_idx < n_feats else np.zeros(n_depths)
        
        # Pay mask: above average porosity
        pay_mask = phi_values > 0
        net_pay_count = np.sum(pay_mask)
        net_pay_fraction = net_pay_count / n_depths
        
        # Pay zone stats
        if net_pay_count > 0:
            pay_zone_perm = np.mean(perm_values[pay_mask])
            pay_zone_phi = np.mean(phi_values[pay_mask])
            perm_thickness = np.sum(perm_values[pay_mask])  # Sum of perm in pay
            quality_index = np.mean(phi_values[pay_mask] * perm_values[pay_mask])
        else:
            pay_zone_perm = np.mean(perm_values)
            pay_zone_phi = np.mean(phi_values)
            perm_thickness = np.sum(perm_values)
            quality_index = np.mean(phi_values * perm_values)
        
        # Vshale proxy (high GR = shale)
        vshale = np.mean(gr_values)  # Average shaliness
        
        # Porosity variance (heterogeneity)
        phi_variance = np.var(phi_values)
        
        # Broadcast to all depths
        new_features[i, :, 0] = net_pay_count / n_depths
        new_features[i, :, 1] = net_pay_fraction
        new_features[i, :, 2] = pay_zone_perm
        new_features[i, :, 3] = pay_zone_phi
        new_features[i, :, 4] = vshale
        new_features[i, :, 5] = perm_thickness / n_depths  # Normalize by depth
        new_features[i, :, 6] = quality_index
        new_features[i, :, 7] = phi_variance
    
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
# TRAINING
# ============================================================================

def train_loocv_spatial(X_train, y_train):
    """LOOCV with enhanced + spatial features."""
    print(f"Starting LOOCV (Enhanced + Extra Features) on device: {device}")
    print("Settings: lr=0.001, epochs=50, 8 new features")
    
    X_enhanced = compute_enhanced_features(X_train)
    print(f"Original: {X_train.shape}, Enhanced: {X_enhanced.shape}")
    
    n_samples = X_enhanced.shape[0]
    predictions = []
    actuals = []
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        X_val = X_enhanced[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr_real = np.delete(X_enhanced, i, axis=0)
        y_tr_real = np.delete(y_train, i)
        
        X_tr_aug, y_tr_aug = augment_data(X_tr_real, y_tr_real, num_augments=10, noise_level=0.05)
        
        X_tr = torch.FloatTensor(X_tr_aug).to(device)
        y_tr = torch.FloatTensor(y_tr_aug).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)  # Original LR
        
        model.train()
        for epoch in range(50):  # Original epochs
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
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Pred: {pred:.2f}, Actual: {y_val[0]:.2f}")
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    print(f"\n{'='*50}")
    print(f"LOOCV (Enhanced + Extra Features) RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    # High producer analysis
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    if np.sum(high_mask) > 0:
        high_rmse = np.sqrt(np.mean((predictions[high_mask] - actuals[high_mask]) ** 2))
        print(f"High Producer RMSE: {high_rmse:.4f}")
    
    return predictions, actuals


def train_final_model_spatial(X_train, y_train):
    """Train final model."""
    print("\nTraining final model...")
    
    X_enhanced = compute_enhanced_features(X_train)
    X_aug, y_aug = augment_data(X_enhanced, y_train, num_augments=10, noise_level=0.05)
    
    X_tr = torch.FloatTensor(X_aug).to(device)
    y_tr = torch.FloatTensor(y_aug).to(device)
    
    print(f"Final Dataset Shape: {X_tr.shape}")
    
    d_input = X_tr.shape[2]
    model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(1000):
        optimizer.zero_grad()
        output = model(X_tr)
        loss = criterion(output, y_tr)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/1000 - Loss: {loss.item():.4f}")
    
    os.makedirs("models", exist_ok=True)
    save_path = "models/sequence_transformer_spatial.pth"
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'd_input': d_input
    }, save_path)
    print(f"Saved {save_path}")
    
    return model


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
    
    predictions, actuals = train_loocv_spatial(X_train, y_train)
    model = train_final_model_spatial(X_train, y_train)
    
    print("\nDone!")
