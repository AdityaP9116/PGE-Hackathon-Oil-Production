"""
Spatial Features Training Script
=================================
Reprocesses data to include X, Y coordinates that were previously excluded.
Also adds derived features.

This script needs the raw CSV file to extract X, Y.
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augmentation import augment_data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# REPROCESS DATA TO INCLUDE X, Y
# ============================================================================

def reprocess_with_spatial(csv_path, X_original, metadata):
    """
    Adds X, Y back to the processed features.
    
    Args:
        csv_path: Path to raw Well_log_data CSV
        X_original: Original processed X_train (71, 21, 20)
        metadata: Pipeline metadata with well IDs
        
    Returns:
        X_with_spatial: (71, 21, 22) - original + X + Y
    """
    print(f"Loading raw CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Get well IDs from metadata
    train_wells = metadata['train_wells']
    print(f"Processing {len(train_wells)} wells")
    
    # Extract X, Y for each well
    n_wells, n_depths, n_feats = X_original.shape
    
    # New array with 2 more features (X, Y)
    X_spatial = np.zeros((n_wells, n_depths, 2))
    
    for i, well_id in enumerate(train_wells):
        well_data = df[df['Well_ID'] == well_id]
        
        # X, Y should be constant per well, take first value
        x_val = well_data['X'].iloc[0]
        y_val = well_data['Y'].iloc[0]
        
        # Broadcast to all depths
        X_spatial[i, :, 0] = x_val
        X_spatial[i, :, 1] = y_val
    
    # Normalize X, Y
    X_flat = X_spatial.reshape(-1, 2)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)
    X_spatial = X_scaled.reshape(n_wells, n_depths, 2)
    
    print(f"X range: {X_spatial[:,:,0].min():.2f} to {X_spatial[:,:,0].max():.2f}")
    print(f"Y range: {X_spatial[:,:,1].min():.2f} to {X_spatial[:,:,1].max():.2f}")
    
    # Concatenate with original features
    X_with_spatial = np.concatenate([X_original, X_spatial], axis=2)
    
    return X_with_spatial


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
# TRAINING
# ============================================================================

def train_loocv_spatial(X_train, y_train):
    """LOOCV with spatial features."""
    print(f"Starting LOOCV (With Spatial) on device: {device}")
    print(f"Input shape: {X_train.shape}")
    
    n_samples = X_train.shape[0]
    predictions = []
    actuals = []
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        X_val = X_train[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr_real = np.delete(X_train, i, axis=0)
        y_tr_real = np.delete(y_train, i)
        
        X_tr_aug, y_tr_aug = augment_data(X_tr_real, y_tr_real, num_augments=10, noise_level=0.05)
        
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
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Pred: {pred:.2f}, Actual: {y_val[0]:.2f}")
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    print(f"\n{'='*50}")
    print(f"LOOCV (With Spatial) RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    if np.sum(high_mask) > 0:
        high_rmse = np.sqrt(np.mean((predictions[high_mask] - actuals[high_mask]) ** 2))
        print(f"High Producer RMSE: {high_rmse:.4f}")
    
    return predictions, actuals


def train_final_model_spatial(X_train, y_train):
    """Train final model with spatial features."""
    print("\nTraining final model with spatial features...")
    
    X_aug, y_aug = augment_data(X_train, y_train, num_augments=10, noise_level=0.05)
    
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
    torch.save({
        'model_state_dict': model.state_dict(),
        'd_input': d_input
    }, "models/spatial_transformer.pth")
    print("Saved models/spatial_transformer.pth")
    
    return model


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Load existing data
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    
    print(f"Original X_train: {X_train.shape}")
    
    # Check if raw CSV exists
    csv_path = "Well_log_data_production_wells.csv"
    if os.path.exists(csv_path):
        # Reprocess to add X, Y
        X_with_spatial = reprocess_with_spatial(csv_path, X_train, meta)
        print(f"With spatial: {X_with_spatial.shape}")
        
        # Add derived features
        X_enhanced = compute_4_features(X_with_spatial)
        print(f"With derived: {X_enhanced.shape}")
    else:
        print(f"WARNING: {csv_path} not found!")
        print("Adding derived features only (no spatial)")
        X_enhanced = compute_4_features(X_train)
    
    print(f"Final X shape: {X_enhanced.shape}")
    
    # Train
    predictions, actuals = train_loocv_spatial(X_enhanced, y_train)
    model = train_final_model_spatial(X_enhanced, y_train)
    
    print("\nDone!")
