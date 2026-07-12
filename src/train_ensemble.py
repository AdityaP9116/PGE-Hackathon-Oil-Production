"""
Ensemble Model - Average Multiple Configurations
=================================================
Trains multiple models with different configurations and averages predictions.
This reduces variance and typically improves generalization.

Ensemble members:
1. 4-feature enhanced (best: 0.5323)
2. 8-feature enhanced (0.5403)  
3. Original augmented (0.56-0.57) - different architecture perspective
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
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

def compute_4_features(X, phi_idx=16, perm_idx=17):
    """4 enhanced features (best performer)."""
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


def compute_8_features(X, phi_idx=16, perm_idx=17, gr_idx=18):
    """8 enhanced features."""
    n_wells, n_depths, n_feats = X.shape
    new_features = np.zeros((n_wells, n_depths, 8))
    
    for i in range(n_wells):
        phi_values = X[i, :, phi_idx]
        perm_values = X[i, :, perm_idx]
        gr_values = X[i, :, gr_idx] if gr_idx < n_feats else np.zeros(n_depths)
        
        pay_mask = phi_values > 0
        net_pay_count = np.sum(pay_mask)
        net_pay_fraction = net_pay_count / n_depths
        
        if net_pay_count > 0:
            pay_zone_perm = np.mean(perm_values[pay_mask])
            pay_zone_phi = np.mean(phi_values[pay_mask])
            perm_thickness = np.sum(perm_values[pay_mask])
            quality_index = np.mean(phi_values[pay_mask] * perm_values[pay_mask])
        else:
            pay_zone_perm = np.mean(perm_values)
            pay_zone_phi = np.mean(phi_values)
            perm_thickness = np.sum(perm_values)
            quality_index = np.mean(phi_values * perm_values)
        
        vshale = np.mean(gr_values)
        phi_variance = np.var(phi_values)
        
        new_features[i, :, 0] = net_pay_count / n_depths
        new_features[i, :, 1] = net_pay_fraction
        new_features[i, :, 2] = pay_zone_perm
        new_features[i, :, 3] = pay_zone_phi
        new_features[i, :, 4] = vshale
        new_features[i, :, 5] = perm_thickness / n_depths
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
# ENSEMBLE TRAINING
# ============================================================================

def train_single_model(X_tr, y_tr, X_val, d_input, epochs=50, lr=0.001):
    """Train a single model and return prediction."""
    model = SequenceTransformer(d_input=d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(X_tr)
        loss = criterion(output, y_tr)
        loss.backward()
        optimizer.step()
    
    model.eval()
    with torch.no_grad():
        pred = model(X_val).item()
    
    return pred


def train_loocv_ensemble(X_train, y_train):
    """LOOCV with ensemble of 3 model configurations."""
    print(f"Starting LOOCV (Ensemble) on device: {device}")
    print("Ensemble members: 4-feat, 8-feat, 4-feat (diff seed)")
    
    # Prepare all feature sets
    X_4feat = compute_4_features(X_train)
    X_8feat = compute_8_features(X_train)
    
    print(f"Original: {X_train.shape}")
    print(f"4-feature: {X_4feat.shape}")
    print(f"8-feature: {X_8feat.shape}")
    
    n_samples = X_train.shape[0]
    ensemble_predictions = []
    individual_preds = {
        '4feat_1': [],
        '4feat_2': [],
        '8feat': []
    }
    actuals = []
    
    for i in range(n_samples):
        # Split data for all feature sets
        X_val_4 = X_4feat[i:i+1]
        X_val_8 = X_8feat[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr_4 = np.delete(X_4feat, i, axis=0)
        X_tr_8 = np.delete(X_8feat, i, axis=0)
        y_tr = np.delete(y_train, i)
        
        # Augment
        X_tr_4_aug, y_tr_aug = augment_data(X_tr_4, y_tr, num_augments=10, noise_level=0.05)
        X_tr_8_aug, _ = augment_data(X_tr_8, y_tr, num_augments=10, noise_level=0.05)
        
        # Convert to tensors
        X_tr_4_t = torch.FloatTensor(X_tr_4_aug).to(device)
        X_tr_8_t = torch.FloatTensor(X_tr_8_aug).to(device)
        y_tr_t = torch.FloatTensor(y_tr_aug).to(device)
        X_val_4_t = torch.FloatTensor(X_val_4).to(device)
        X_val_8_t = torch.FloatTensor(X_val_8).to(device)
        
        # Train ensemble members
        # Model 1: 4-feature
        torch.manual_seed(42)
        pred1 = train_single_model(X_tr_4_t, y_tr_t, X_val_4_t, d_input=X_tr_4_t.shape[2])
        
        # Model 2: 4-feature with different seed
        torch.manual_seed(123)
        pred2 = train_single_model(X_tr_4_t, y_tr_t, X_val_4_t, d_input=X_tr_4_t.shape[2])
        
        # Model 3: 8-feature
        torch.manual_seed(42)
        pred3 = train_single_model(X_tr_8_t, y_tr_t, X_val_8_t, d_input=X_tr_8_t.shape[2])
        
        # Ensemble: weighted average (best model gets more weight)
        # 4-feat performed best, so weight it higher
        ensemble_pred = 0.5 * pred1 + 0.25 * pred2 + 0.25 * pred3
        
        ensemble_predictions.append(ensemble_pred)
        individual_preds['4feat_1'].append(pred1)
        individual_preds['4feat_2'].append(pred2)
        individual_preds['8feat'].append(pred3)
        actuals.append(y_val[0])
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Ensemble: {ensemble_pred:.2f}, Actual: {y_val[0]:.2f}")
    
    # Calculate RMSEs
    ensemble_predictions = np.array(ensemble_predictions)
    actuals = np.array(actuals)
    
    ensemble_rmse = np.sqrt(np.mean((ensemble_predictions - actuals) ** 2))
    
    print(f"\n{'='*60}")
    print(f"ENSEMBLE RMSE: {ensemble_rmse:.4f}")
    print(f"{'='*60}")
    
    # Individual model RMSEs for comparison
    for name, preds in individual_preds.items():
        preds = np.array(preds)
        rmse = np.sqrt(np.mean((preds - actuals) ** 2))
        print(f"{name} RMSE: {rmse:.4f}")
    
    # High producer analysis
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    if np.sum(high_mask) > 0:
        high_rmse = np.sqrt(np.mean((ensemble_predictions[high_mask] - actuals[high_mask]) ** 2))
        print(f"\nHigh Producer RMSE: {high_rmse:.4f}")
    
    return ensemble_predictions, actuals


def train_final_ensemble(X_train, y_train):
    """Train final ensemble models."""
    print("\nTraining final ensemble models...")
    
    X_4feat = compute_4_features(X_train)
    X_8feat = compute_8_features(X_train)
    
    X_4_aug, y_aug = augment_data(X_4feat, y_train, num_augments=10, noise_level=0.05)
    X_8_aug, _ = augment_data(X_8feat, y_train, num_augments=10, noise_level=0.05)
    
    X_4_t = torch.FloatTensor(X_4_aug).to(device)
    X_8_t = torch.FloatTensor(X_8_aug).to(device)
    y_t = torch.FloatTensor(y_aug).to(device)
    
    print(f"Training 3 models...")
    
    models = []
    configs = [
        ('4feat_1', X_4_t, 42),
        ('4feat_2', X_4_t, 123),
        ('8feat', X_8_t, 42)
    ]
    
    for name, X_tr, seed in configs:
        torch.manual_seed(seed)
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        model.train()
        for epoch in range(1000):
            optimizer.zero_grad()
            output = model(X_tr)
            loss = criterion(output, y_t)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 500 == 0:
                print(f"{name} - Epoch {epoch+1}/1000 - Loss: {loss.item():.4f}")
        
        models.append((name, model, d_input))
    
    os.makedirs("models", exist_ok=True)
    
    # Save all models
    ensemble_data = {
        'models': [(name, model.state_dict(), d_input) for name, model, d_input in models],
        'weights': [0.5, 0.25, 0.25]
    }
    torch.save(ensemble_data, "models/ensemble_models.pth")
    print(f"Saved models/ensemble_models.pth")
    
    return models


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
    
    predictions, actuals = train_loocv_ensemble(X_train, y_train)
    models = train_final_ensemble(X_train, y_train)
    
    print("\nDone!")
