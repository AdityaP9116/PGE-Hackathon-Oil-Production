"""
Mixture of Experts (MoE) Model
===============================
Multiple expert networks with a learned gating network that decides
which expert(s) to use for each input.

Architecture:
- Gating Network: Learns soft routing weights
- Expert 1: General predictions
- Expert 2: High-value specialist  
- Expert 3: Low-value specialist

Output = Σ(gate_weight_i × expert_i_output)
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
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
# EXPERT NETWORK
# ============================================================================

class Expert(nn.Module):
    """Single expert: Small Transformer."""
    def __init__(self, d_input, d_model=24, nhead=4, num_layers=1, dropout=0.1):
        super(Expert, self).__init__()
        self.embedding = nn.Linear(d_input, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, 
            dim_feedforward=d_model*2, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)
        
    def forward(self, x):
        x = self.embedding(x)
        x = x + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.fc(x).squeeze(-1)


class GatingNetwork(nn.Module):
    """Gating network: Learns which expert to use."""
    def __init__(self, d_input, num_experts, d_model=16):
        super(GatingNetwork, self).__init__()
        # Global feature extraction
        self.embedding = nn.Linear(d_input, d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_experts)
        )
        
    def forward(self, x):
        # x: (batch, seq_len, d_input)
        x = self.embedding(x)  # (batch, seq_len, d_model)
        x = x.transpose(1, 2)  # (batch, d_model, seq_len)
        x = self.pool(x).squeeze(-1)  # (batch, d_model)
        gate_logits = self.gate(x)  # (batch, num_experts)
        return F.softmax(gate_logits, dim=-1)


class MixtureOfExperts(nn.Module):
    """MoE: Gating + Multiple Experts."""
    def __init__(self, d_input, num_experts=3, d_model=24, dropout=0.1):
        super(MixtureOfExperts, self).__init__()
        
        self.num_experts = num_experts
        
        # Create experts
        self.experts = nn.ModuleList([
            Expert(d_input, d_model=d_model, nhead=4, num_layers=1, dropout=dropout)
            for _ in range(num_experts)
        ])
        
        # Gating network
        self.gate = GatingNetwork(d_input, num_experts, d_model=16)
        
    def forward(self, x, return_gates=False):
        # Get gate weights
        gate_weights = self.gate(x)  # (batch, num_experts)
        
        # Get expert outputs
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # (batch, num_experts)
        
        # Weighted sum
        output = (gate_weights * expert_outputs).sum(dim=1)  # (batch,)
        
        if return_gates:
            return output, gate_weights
        return output


# ============================================================================
# TRAINING
# ============================================================================

def train_loocv_moe(X_train, y_train):
    """LOOCV with MoE model."""
    print(f"Starting LOOCV (Mixture of Experts) on device: {device}")
    print("3 Experts with learned gating")
    
    X_enhanced = compute_4_features(X_train)
    print(f"Enhanced: {X_enhanced.shape}")
    
    n_samples = X_enhanced.shape[0]
    predictions = []
    actuals = []
    all_gates = []
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        X_val = X_enhanced[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr = np.delete(X_enhanced, i, axis=0)
        y_tr = np.delete(y_train, i)
        
        # Augment (5x, 5% noise - optimal)
        X_tr_aug, y_tr_aug = augment_data(X_tr, y_tr, num_augments=5, noise_level=0.05)
        
        X_t = torch.FloatTensor(X_tr_aug).to(device)
        y_t = torch.FloatTensor(y_tr_aug).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        
        d_input = X_t.shape[2]
        model = MixtureOfExperts(d_input=d_input, num_experts=3, d_model=24, dropout=0.1).to(device)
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
            pred, gates = model(X_val_t, return_gates=True)
            pred = pred.item()
            gates = gates.cpu().numpy()[0]
        
        predictions.append(pred)
        actuals.append(y_val[0])
        all_gates.append(gates)
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Pred: {pred:.2f}, Actual: {y_val[0]:.2f}, Gates: [{gates[0]:.2f}, {gates[1]:.2f}, {gates[2]:.2f}]")
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    all_gates = np.array(all_gates)
    
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    
    print(f"\n{'='*60}")
    print(f"MoE RMSE: {rmse:.4f}")
    print(f"{'='*60}")
    
    # Gate usage analysis
    print(f"\nGate Usage (Average):")
    print(f"  Expert 1: {all_gates[:, 0].mean():.2%}")
    print(f"  Expert 2: {all_gates[:, 1].mean():.2%}")
    print(f"  Expert 3: {all_gates[:, 2].mean():.2%}")
    
    # High producer analysis
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    if np.sum(high_mask) > 0:
        high_rmse = np.sqrt(np.mean((predictions[high_mask] - actuals[high_mask]) ** 2))
        print(f"\nHigh Producer RMSE: {high_rmse:.4f}")
        print(f"High Producer Gate Usage:")
        print(f"  Expert 1: {all_gates[high_mask, 0].mean():.2%}")
        print(f"  Expert 2: {all_gates[high_mask, 1].mean():.2%}")
        print(f"  Expert 3: {all_gates[high_mask, 2].mean():.2%}")
    
    return predictions, actuals, rmse


def train_final_moe(X_train, y_train):
    """Train final MoE model."""
    print("\nTraining final MoE model...")
    
    X_enhanced = compute_4_features(X_train)
    X_aug, y_aug = augment_data(X_enhanced, y_train, num_augments=5, noise_level=0.05)
    
    X_t = torch.FloatTensor(X_aug).to(device)
    y_t = torch.FloatTensor(y_aug).to(device)
    
    print(f"Training data: {X_t.shape}")
    
    d_input = X_t.shape[2]
    model = MixtureOfExperts(d_input=d_input, num_experts=3, d_model=32, dropout=0.2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(1000):
        optimizer.zero_grad()
        output = model(X_t)
        loss = criterion(output, y_t)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 200 == 0:
            print(f"Epoch {epoch+1}/1000 - Loss: {loss.item():.4f}")
    
    os.makedirs("models", exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'd_input': d_input
    }, "models/moe_model.pth")
    print("\nSaved models/moe_model.pth")
    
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
    
    # LOOCV
    predictions, actuals, rmse = train_loocv_moe(X_train, y_train)
    
    # Train final
    model = train_final_moe(X_train, y_train)
    
    print("\nDone!")
