"""
Enhanced Features Training Script
==================================
Adds derived features:
- Net Pay Thickness (count of good reservoir points)
- Net Pay Fraction (% of well that is pay)  
- Pay Zone Permeability (avg perm in pay zones)
- X, Y spatial coordinates
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from augmentation import augment_data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

def compute_derived_features(X, phi_col_idx=16, perm_col_idx=17, phi_threshold=0.15):
    """
    Computes derived features for each well.
    
    Args:
        X: shape (n_wells, n_depths, n_features) - SCALED data
        phi_col_idx: index of porosity column in the feature array
        perm_col_idx: index of permeability column
        phi_threshold: threshold for "good" rock (in SCALED space, ~0 is mean)
        
    Returns:
        X_enhanced: shape (n_wells, n_depths, n_features + 4)
    """
    n_wells, n_depths, n_feats = X.shape
    
    # New features to add (broadcasted to all depths)
    # 1. Net Pay Count (how many depth points are "good")
    # 2. Net Pay Fraction (net pay / total)
    # 3. Pay Zone Avg Permeability
    # 4. Pay Zone Avg Porosity
    
    new_features = np.zeros((n_wells, n_depths, 4))
    
    for i in range(n_wells):
        phi_values = X[i, :, phi_col_idx]  # Porosity for all depths
        perm_values = X[i, :, perm_col_idx]  # Permeability for all depths
        
        # In scaled space, values > 0 are above average
        # Let's use phi > 0 as "above average porosity" = pay
        pay_mask = phi_values > 0  # Above average porosity
        
        net_pay_count = np.sum(pay_mask)
        net_pay_fraction = net_pay_count / n_depths
        
        # Average permeability in pay zones (if any)
        if net_pay_count > 0:
            pay_zone_perm = np.mean(perm_values[pay_mask])
            pay_zone_phi = np.mean(phi_values[pay_mask])
        else:
            pay_zone_perm = np.mean(perm_values)  # Fallback to overall mean
            pay_zone_phi = np.mean(phi_values)
        
        # Broadcast to all depths (same value for whole well)
        new_features[i, :, 0] = net_pay_count / n_depths  # Normalize to 0-1
        new_features[i, :, 1] = net_pay_fraction
        new_features[i, :, 2] = pay_zone_perm
        new_features[i, :, 3] = pay_zone_phi
    
    # Concatenate
    X_enhanced = np.concatenate([X, new_features], axis=2)
    
    return X_enhanced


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
        x = x.mean(dim=1)  # Global average pooling
        x = self.dropout(x)
        x = self.fc(x)
        return x.squeeze(-1)


# ============================================================================
# TRAINING WITH ENHANCED FEATURES
# ============================================================================

def train_loocv_enhanced(X_train, y_train):
    """LOOCV with enhanced features."""
    print(f"Starting LOOCV (Enhanced Features) on device: {device}")
    
    # Add derived features
    print("Computing derived features...")
    X_enhanced = compute_derived_features(X_train)
    print(f"Original shape: {X_train.shape}, Enhanced shape: {X_enhanced.shape}")
    
    n_samples = X_enhanced.shape[0]
    predictions = []
    actuals = []
    
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        # Leave-one-out split
        X_val = X_enhanced[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr_real = np.delete(X_enhanced, i, axis=0)
        y_tr_real = np.delete(y_train, i)
        
        # Augment training data
        X_tr_aug, y_tr_aug = augment_data(X_tr_real, y_tr_real, num_augments=10, noise_level=0.05)
        
        X_tr = torch.FloatTensor(X_tr_aug).to(device)
        y_tr = torch.FloatTensor(y_tr_aug).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        
        # Model with new input dimension
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Train
        model.train()
        for epoch in range(50):
            optimizer.zero_grad()
            output = model(X_tr)
            loss = criterion(output, y_tr)
            loss.backward()
            optimizer.step()
        
        # Predict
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
    print(f"LOOCV (Enhanced Features) RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    # High producer analysis
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    if np.sum(high_mask) > 0:
        high_rmse = np.sqrt(np.mean((predictions[high_mask] - actuals[high_mask]) ** 2))
        print(f"High Producer RMSE: {high_rmse:.4f}")
    
    return predictions, actuals


def train_final_model_enhanced(X_train, y_train):
    """Train final model with enhanced features."""
    print("\nTraining final enhanced model...")
    
    # Add derived features
    X_enhanced = compute_derived_features(X_train)
    
    # Augment
    X_aug, y_aug = augment_data(X_enhanced, y_train, num_augments=10, noise_level=0.05)
    
    X_tr = torch.FloatTensor(X_aug).to(device)
    y_tr = torch.FloatTensor(y_aug).to(device)
    
    print(f"Final Dataset Shape: {X_tr.shape}")
    
    # Larger model for final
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
    save_path = "models/sequence_transformer_enhanced_features.pth"
    
    # Save model and feature info
    torch.save({
        'model_state_dict': model.state_dict(),
        'd_input': d_input,
        'original_features': X_train.shape[2],
        'enhanced_features': X_enhanced.shape[2]
    }, save_path)
    print(f"Saved {save_path}")
    
    return model


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Load data
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    
    print(f"Loaded X_train: {X_train.shape}")
    print(f"Loaded y_train: {y_train.shape}")
    
    # LOOCV
    predictions, actuals = train_loocv_enhanced(X_train, y_train)
    
    # Final model
    model = train_final_model_enhanced(X_train, y_train)
    
    print("\nDone!")
