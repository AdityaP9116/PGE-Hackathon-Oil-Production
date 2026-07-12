"""
LSTM → Transformer Hybrid Model
=================================
Two-stage architecture:
1. LSTM: Captures local sequential patterns in depth
2. Transformer: Adds global attention over LSTM outputs

This combines:
- LSTM's strength in sequential/local dependencies
- Transformer's strength in global relationships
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
# LSTM → TRANSFORMER HYBRID MODEL
# ============================================================================

class LSTMTransformer(nn.Module):
    """
    Hybrid: LSTM first, then Transformer.
    
    Flow:
    Input → LSTM → LSTM features → Transformer → Output
    """
    def __init__(self, d_input, d_lstm=32, d_model=32, nhead=4, 
                 lstm_layers=1, transformer_layers=1, dropout=0.1):
        super(LSTMTransformer, self).__init__()
        
        # Stage 1: Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=d_input,
            hidden_size=d_lstm,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )
        
        # Stage 2: Transformer on LSTM output
        # LSTM output is 2*d_lstm (bidirectional)
        self.lstm_to_transformer = nn.Linear(d_lstm * 2, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, 
            dim_feedforward=d_model*2, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        
        # Output
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 1)
        
    def forward(self, x):
        # Stage 1: LSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq, 2*d_lstm)
        
        # Stage 2: Project and Transformer
        x = self.lstm_to_transformer(lstm_out)  # (batch, seq, d_model)
        x = x + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer(x)  # (batch, seq, d_model)
        
        # Pool and output
        x = x.mean(dim=1)  # (batch, d_model)
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)


# ============================================================================
# TRAINING
# ============================================================================

def train_loocv_hybrid(X_train, y_train):
    """LOOCV with LSTM-Transformer hybrid."""
    print(f"Starting LOOCV (LSTM→Transformer) on device: {device}")
    print("Architecture: BiLSTM → Transformer")
    
    X_enhanced = compute_4_features(X_train)
    print(f"Enhanced: {X_enhanced.shape}")
    
    n_samples = X_enhanced.shape[0]
    predictions = []
    actuals = []
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        X_val = X_enhanced[i:i+1]
        y_val = y_train[i:i+1]
        
        X_tr = np.delete(X_enhanced, i, axis=0)
        y_tr = np.delete(y_train, i)
        
        # Optimal augmentation
        X_tr_aug, y_tr_aug = augment_data(X_tr, y_tr, num_augments=5, noise_level=0.05)
        
        X_t = torch.FloatTensor(X_tr_aug).to(device)
        y_t = torch.FloatTensor(y_tr_aug).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        
        d_input = X_t.shape[2]
        model = LSTMTransformer(
            d_input=d_input, 
            d_lstm=32,  # Best from grid search
            d_model=32,  # Best from grid search
            nhead=4,
            lstm_layers=1, 
            transformer_layers=1, 
            dropout=0.1
        ).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        for _ in range(50):  # Best from grid search
            optimizer.zero_grad()
            output = model(X_t)
            loss = criterion(output, y_t)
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
    
    print(f"\n{'='*60}")
    print(f"LSTM→Transformer RMSE: {rmse:.4f}")
    print(f"{'='*60}")
    
    # High producer analysis
    q75 = np.percentile(actuals, 75)
    high_mask = actuals > q75
    if np.sum(high_mask) > 0:
        high_rmse = np.sqrt(np.mean((predictions[high_mask] - actuals[high_mask]) ** 2))
        print(f"High Producer RMSE: {high_rmse:.4f}")
    
    return predictions, actuals, rmse


def train_final_hybrid(X_train, y_train):
    """Train final hybrid model."""
    print("\nTraining final LSTM→Transformer model...")
    
    X_enhanced = compute_4_features(X_train)
    X_aug, y_aug = augment_data(X_enhanced, y_train, num_augments=5, noise_level=0.05)
    
    X_t = torch.FloatTensor(X_aug).to(device)
    y_t = torch.FloatTensor(y_aug).to(device)
    
    print(f"Training data: {X_t.shape}")
    
    d_input = X_t.shape[2]
    model = LSTMTransformer(
        d_input=d_input, 
        d_lstm=48, 
        d_model=48, 
        nhead=4,
        lstm_layers=2, 
        transformer_layers=2, 
        dropout=0.2
    ).to(device)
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
    }, "models/lstm_transformer.pth")
    print("\nSaved models/lstm_transformer.pth")
    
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
    predictions, actuals, rmse = train_loocv_hybrid(X_train, y_train)
    
    # Train final
    model = train_final_hybrid(X_train, y_train)
    
    print("\nDone!")
