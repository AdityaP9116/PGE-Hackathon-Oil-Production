"""
Residual Correction Model
==========================
Two-stage approach:
1. Base Model: Predicts general trend (best config: 5x aug, 5% noise)
2. Correction Model: Predicts residuals (errors) of base model

Final Prediction = Base Prediction + Correction

This helps fix systematic errors, especially for high/low producers.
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
# MODELS
# ============================================================================

class SequenceTransformer(nn.Module):
    """Base model: Original Transformer."""
    def __init__(self, d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1):
        super(SequenceTransformer, self).__init__()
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
        x = x + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)


class CorrectionModel(nn.Module):
    """Correction model: Smaller network to predict residuals."""
    def __init__(self, d_input, d_model=16, nhead=2, num_layers=1, dropout=0.1):
        super(CorrectionModel, self).__init__()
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
        x = x + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_base_model(X_tr, y_tr, epochs=50):
    """Train base model."""
    d_input = X_tr.shape[2]
    model = SequenceTransformer(d_input=d_input).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    X_t = torch.FloatTensor(X_tr).to(device)
    y_t = torch.FloatTensor(y_tr).to(device)
    
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()
    
    return model


def train_correction_model(X_tr, residuals, epochs=50):
    """Train correction model on residuals."""
    d_input = X_tr.shape[2]
    model = CorrectionModel(d_input=d_input).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0005)  # Lower LR for fine-tuning
    criterion = nn.MSELoss()
    
    X_t = torch.FloatTensor(X_tr).to(device)
    r_t = torch.FloatTensor(residuals).to(device)
    
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), r_t)
        loss.backward()
        optimizer.step()
    
    return model


# ============================================================================
# LOOCV WITH RESIDUAL CORRECTION
# ============================================================================

def train_loocv_residual(X_train, y_train):
    """LOOCV with two-stage residual correction."""
    print(f"Starting LOOCV (Residual Correction) on device: {device}")
    print("Stage 1: Base model | Stage 2: Correction model")
    
    X_enhanced = compute_4_features(X_train)
    print(f"Enhanced: {X_enhanced.shape}")
    
    n_samples = X_enhanced.shape[0]
    
    # Store predictions at each stage
    base_predictions = []
    final_predictions = []
    actuals = []
    
    for i in range(n_samples):
        X_val = X_enhanced[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr = np.delete(X_enhanced, i, axis=0)
        y_tr = np.delete(y_train, i)
        
        # Augment training data (5x, 5% noise)
        X_tr_aug, y_tr_aug = augment_data(X_tr, y_tr, num_augments=5, noise_level=0.05)
        
        # Stage 1: Train base model
        base_model = train_base_model(X_tr_aug, y_tr_aug, epochs=50)
        
        # Get base predictions on training data (for residual calculation)
        base_model.eval()
        with torch.no_grad():
            X_tr_t = torch.FloatTensor(X_tr).to(device)
            base_train_preds = base_model(X_tr_t).cpu().numpy()
        
        # Calculate residuals (actual - predicted)
        residuals = y_tr - base_train_preds
        
        # Augment residuals for correction model
        X_tr_aug_corr, residuals_aug = augment_data(X_tr, residuals, num_augments=5, noise_level=0.05)
        
        # Stage 2: Train correction model on residuals
        correction_model = train_correction_model(X_tr_aug_corr, residuals_aug, epochs=50)
        
        # Predict on validation
        base_model.eval()
        correction_model.eval()
        
        X_val_t = torch.FloatTensor(X_val).to(device)
        with torch.no_grad():
            base_pred = base_model(X_val_t).item()
            correction = correction_model(X_val_t).item()
        
        final_pred = base_pred + correction
        
        base_predictions.append(base_pred)
        final_predictions.append(final_pred)
        actuals.append(y_val[0])
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Base: {base_pred:.2f}, Final: {final_pred:.2f}, Actual: {y_val[0]:.2f}")
    
    base_predictions = np.array(base_predictions)
    final_predictions = np.array(final_predictions)
    actuals = np.array(actuals)
    
    # Calculate metrics
    base_rmse = np.sqrt(np.mean((base_predictions - actuals) ** 2))
    final_rmse = np.sqrt(np.mean((final_predictions - actuals) ** 2))
    
    print(f"\n{'='*60}")
    print(f"BASE MODEL RMSE:     {base_rmse:.4f}")
    print(f"CORRECTED RMSE:      {final_rmse:.4f}")
    print(f"IMPROVEMENT:         {(base_rmse - final_rmse):.4f} ({(base_rmse - final_rmse)/base_rmse*100:.1f}%)")
    print(f"{'='*60}")
    
    # High producer analysis
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    if np.sum(high_mask) > 0:
        base_high_rmse = np.sqrt(np.mean((base_predictions[high_mask] - actuals[high_mask]) ** 2))
        final_high_rmse = np.sqrt(np.mean((final_predictions[high_mask] - actuals[high_mask]) ** 2))
        print(f"\nHigh Producer RMSE:")
        print(f"  Base:      {base_high_rmse:.4f}")
        print(f"  Corrected: {final_high_rmse:.4f}")
    
    return final_predictions, actuals, final_rmse


def train_final_models(X_train, y_train):
    """Train final base + correction models."""
    print("\nTraining final models...")
    
    X_enhanced = compute_4_features(X_train)
    X_aug, y_aug = augment_data(X_enhanced, y_train, num_augments=5, noise_level=0.05)
    
    print(f"Training data: {X_aug.shape}")
    
    # Train final base model (larger)
    d_input = X_aug.shape[2]
    base_model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
    optimizer = optim.Adam(base_model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    X_t = torch.FloatTensor(X_aug).to(device)
    y_t = torch.FloatTensor(y_aug).to(device)
    
    print("Training base model (1000 epochs)...")
    base_model.train()
    for epoch in range(1000):
        optimizer.zero_grad()
        loss = criterion(base_model(X_t), y_t)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 200 == 0:
            print(f"  Epoch {epoch+1}/1000 - Loss: {loss.item():.4f}")
    
    # Get residuals
    base_model.eval()
    with torch.no_grad():
        X_orig_t = torch.FloatTensor(X_enhanced).to(device)
        base_preds = base_model(X_orig_t).cpu().numpy()
    
    residuals = y_train - base_preds
    X_res_aug, res_aug = augment_data(X_enhanced, residuals, num_augments=5, noise_level=0.05)
    
    # Train correction model (smaller)
    correction_model = CorrectionModel(d_input=d_input, d_model=32, nhead=2, num_layers=2, dropout=0.2).to(device)
    optimizer = optim.Adam(correction_model.parameters(), lr=0.0005)
    
    X_res_t = torch.FloatTensor(X_res_aug).to(device)
    res_t = torch.FloatTensor(res_aug).to(device)
    
    print("Training correction model (500 epochs)...")
    correction_model.train()
    for epoch in range(500):
        optimizer.zero_grad()
        loss = criterion(correction_model(X_res_t), res_t)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1}/500 - Loss: {loss.item():.4f}")
    
    # Save models
    os.makedirs("models", exist_ok=True)
    torch.save({
        'base_model': base_model.state_dict(),
        'correction_model': correction_model.state_dict(),
        'd_input': d_input
    }, "models/residual_correction.pth")
    print("\nSaved models/residual_correction.pth")
    
    return base_model, correction_model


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
    
    # LOOCV
    predictions, actuals, rmse = train_loocv_residual(X_train, y_train)
    
    # Train final models
    base_model, correction_model = train_final_models(X_train, y_train)
    
    print("\nDone!")
