"""
Physics-Based Feature Interactions
====================================
Adds domain-meaningful feature combinations used by petrophysicists:
- Flow Capacity: phi × perm
- Lithology Ratio: Vp / Vs  
- Impedance-Porosity: AI × phi
- Fluid Indicator: SI / AI
- Shear Quality: G0 / K0

Feature indices (after excluding Well_ID, X, Y):
Z:0, AI:1, SI:2, Vp:3, Vs:4, rho_b:5, rho_f:6, rho_m:7, 
K0:8, Kdry:9, Kf:10, Ksat:11, G0:12, Gdry:13, Gsat:14, 
facies:15, phi:16, perm:17, GR:18, Sand_Prop:19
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

# Feature indices
IDX = {
    'Z': 0, 'AI': 1, 'SI': 2, 'Vp': 3, 'Vs': 4,
    'rho_b': 5, 'rho_f': 6, 'rho_m': 7,
    'K0': 8, 'Kdry': 9, 'Kf': 10, 'Ksat': 11,
    'G0': 12, 'Gdry': 13, 'Gsat': 14,
    'facies': 15, 'phi': 16, 'perm': 17, 'GR': 18, 'Sand_Prop': 19
}

# ============================================================================
# PHYSICS-BASED FEATURE ENGINEERING
# ============================================================================

def compute_physics_features(X):
    """
    Adds physics-based feature interactions.
    """
    n_wells, n_depths, n_feats = X.shape
    
    # Get feature arrays
    phi = X[:, :, IDX['phi']]
    perm = X[:, :, IDX['perm']]
    Vp = X[:, :, IDX['Vp']]
    Vs = X[:, :, IDX['Vs']]
    AI = X[:, :, IDX['AI']]
    SI = X[:, :, IDX['SI']]
    K0 = X[:, :, IDX['K0']]
    G0 = X[:, :, IDX['G0']]
    GR = X[:, :, IDX['GR']]
    
    # Create interaction features
    interactions = []
    
    # 1. Flow Capacity: phi × perm (storage × flow)
    flow_capacity = phi * perm
    interactions.append(flow_capacity)
    
    # 2. Vp/Vs ratio (lithology indicator, sand vs shale)
    # Avoid division by zero
    vp_vs_ratio = np.where(np.abs(Vs) > 0.01, Vp / Vs, 0)
    interactions.append(vp_vs_ratio)
    
    # 3. AI × phi (impedance-porosity relationship)
    ai_phi = AI * phi
    interactions.append(ai_phi)
    
    # 4. SI / AI (Poisson's ratio proxy, fluid indicator)
    si_ai_ratio = np.where(np.abs(AI) > 0.01, SI / AI, 0)
    interactions.append(si_ai_ratio)
    
    # 5. G0 / K0 (shear to bulk modulus, rock quality)
    g_k_ratio = np.where(np.abs(K0) > 0.01, G0 / K0, 0)
    interactions.append(g_k_ratio)
    
    # 6. perm / GR (permeability normalized by shaliness - clean sand indicator)
    perm_gr = np.where(np.abs(GR) > 0.01, perm / (GR + 1), perm)
    interactions.append(perm_gr)
    
    # Stack interactions
    interaction_array = np.stack(interactions, axis=2)  # (n_wells, n_depths, 6)
    
    print(f"Added 6 physics-based interactions")
    
    return np.concatenate([X, interaction_array], axis=2)


def compute_pay_features(X, phi_idx=16, perm_idx=17):
    """Original 4 derived features."""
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

def train_loocv_physics(X_train, y_train):
    """LOOCV with physics features."""
    print(f"Starting LOOCV (Physics Features) on device: {device}")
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
    print(f"LOOCV (Physics Features) RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    if np.sum(high_mask) > 0:
        high_rmse = np.sqrt(np.mean((predictions[high_mask] - actuals[high_mask]) ** 2))
        print(f"High Producer RMSE: {high_rmse:.4f}")
    
    return predictions, actuals


def train_final_model_physics(X_train, y_train):
    """Train final model with physics features."""
    print("\nTraining final model...")
    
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
    }, "models/physics_transformer.pth")
    print("Saved models/physics_transformer.pth")
    
    return model


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    
    print(f"Original X_train: {X_train.shape}")
    
    # Add physics-based interactions first
    X_physics = compute_physics_features(X_train)
    print(f"With physics: {X_physics.shape}")
    
    # Then add pay zone features
    X_final = compute_pay_features(X_physics)
    print(f"With pay features: {X_final.shape}")
    
    # Train
    predictions, actuals = train_loocv_physics(X_final, y_train)
    model = train_final_model_physics(X_final, y_train)
    
    print("\nDone!")
