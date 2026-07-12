"""
Huber Loss Training - Based on Best Model (0.56 RMSE)
======================================================
Uses Huber Loss instead of MSE for outlier robustness.
Same architecture as the original best model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
import os
import sys

sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'src'))

try:
    from src.augmentation import augment_data
except ImportError:
    from augmentation import augment_data

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SequenceTransformer(nn.Module):
    """Same architecture as best model."""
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
        x = x + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        return self.fc(x).squeeze()


def train_loocv_huber(X_train, y_train, delta=1.0):
    """
    LOOCV with Huber Loss (same settings as best model).
    delta: Threshold for Huber Loss (errors < delta use MSE, > delta use MAE)
    """
    print(f"Starting LOOCV (Huber Loss, delta={delta}) on device: {device}")
    print(f"Architecture: d_model=32, num_layers=2 (same as best model)")
    
    n_samples = len(X_train)
    predictions = []
    actuals = []
    
    # Huber Loss - key change!
    criterion = nn.HuberLoss(delta=delta)
    
    for i in range(n_samples):
        # Leave one out
        mask = np.ones(n_samples, dtype=bool)
        mask[i] = False
        
        X_tr_real = X_train[mask]
        y_tr_real = y_train[mask]
        X_val = torch.FloatTensor(X_train[i:i+1]).to(device)
        y_val = y_train[i]
        
        # Augment training data (same as best model)
        X_tr_aug, y_tr_aug = augment_data(X_tr_real, y_tr_real, num_augments=10, noise_level=0.05)
        
        X_tr = torch.FloatTensor(X_tr_aug).to(device)
        y_tr = torch.FloatTensor(y_tr_aug).to(device)
        
        # Same small architecture as best model
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Same 50 epochs as best model
        model.train()
        for epoch in range(50):
            optimizer.zero_grad()
            output = model(X_tr)
            loss = criterion(output, y_tr)  # Huber instead of MSE
            loss.backward()
            optimizer.step()
        
        # Predict
        model.eval()
        with torch.no_grad():
            pred = model(X_val).item()
        
        predictions.append(pred)
        actuals.append(y_val)
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Pred: {pred:.2f}, Actual: {y_val:.2f}")
    
    return np.array(predictions), np.array(actuals)


def train_final_model_huber(X_train, y_train, delta=1.0):
    """Train final model with Huber Loss."""
    print("\nTraining final Huber model...")
    
    X_aug, y_aug = augment_data(X_train, y_train, num_augments=10, noise_level=0.05)
    
    X_tr = torch.FloatTensor(X_aug).to(device)
    y_tr = torch.FloatTensor(y_aug).to(device)
    
    print(f"Final Dataset Shape: {X_tr.shape}")
    
    # Larger model for final training (same as best)
    d_input = X_tr.shape[2]
    model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    criterion = nn.HuberLoss(delta=delta)
    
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
    save_path = "models/sequence_transformer_huber.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Saved {save_path}")
    
    return model


if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    
    print(f"Loaded X_train: {X_train.shape}")
    print(f"Loaded y_train: {y_train.shape}")
    
    # Try different delta values
    # delta=1.0 is standard, lower values (0.5) are more aggressive against outliers
    delta = 0.5
    
    # LOOCV with Huber Loss
    preds, acts = train_loocv_huber(X_train, y_train, delta=delta)
    
    rmse = np.sqrt(np.mean((preds - acts)**2))
    print(f"\n{'='*50}")
    print(f"LOOCV Huber (delta={delta}) RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    # Train final model
    train_final_model_huber(X_train, y_train, delta=delta)
