"""
Enhanced Training with More Epochs per Fold
============================================
Uses the SAME architecture as final model (d_model=64, 3 layers)
and more epochs per fold (150) for better validation estimate.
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
    """Larger architecture matching final model."""
    def __init__(self, d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2):
        super(SequenceTransformer, self).__init__()
        
        self.d_model = d_model
        self.embedding = nn.Linear(d_input, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, 
            dim_feedforward=d_model*4, dropout=dropout, batch_first=True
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


def train_loocv_enhanced(X_train, y_train, epochs_per_fold=150):
    """
    Enhanced LOOCV with more epochs and larger model.
    """
    print(f"Starting Enhanced LOOCV on device: {device}")
    print(f"Epochs per fold: {epochs_per_fold}")
    print(f"Architecture: d_model=64, num_layers=3")
    
    n_samples = len(X_train)
    predictions = []
    actuals = []
    
    for i in range(n_samples):
        # Leave one out
        mask = np.ones(n_samples, dtype=bool)
        mask[i] = False
        
        X_tr_real = X_train[mask]
        y_tr_real = y_train[mask]
        X_val = torch.FloatTensor(X_train[i:i+1]).to(device)
        y_val = y_train[i]
        
        # Augment training data
        X_tr_aug, y_tr_aug = augment_data(X_tr_real, y_tr_real, num_augments=10, noise_level=0.05)
        
        X_tr = torch.FloatTensor(X_tr_aug).to(device)
        y_tr = torch.FloatTensor(y_tr_aug).to(device)
        
        # Use SAME architecture as final model
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_per_fold)
        
        # Train with MORE epochs
        model.train()
        for epoch in range(epochs_per_fold):
            optimizer.zero_grad()
            output = model(X_tr)
            loss = nn.MSELoss()(output, y_tr)
            loss.backward()
            optimizer.step()
            scheduler.step()
        
        # Predict
        model.eval()
        with torch.no_grad():
            pred = model(X_val).item()
        
        predictions.append(pred)
        actuals.append(y_val)
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Pred: {pred:.2f}, Actual: {y_val:.2f}")
    
    return np.array(predictions), np.array(actuals)


def train_final_model_enhanced(X_train, y_train):
    """Train final model with same settings."""
    print("\nTraining final enhanced model...")
    
    X_aug, y_aug = augment_data(X_train, y_train, num_augments=10, noise_level=0.05)
    
    X_tr = torch.FloatTensor(X_aug).to(device)
    y_tr = torch.FloatTensor(y_aug).to(device)
    
    print(f"Final Dataset Shape: {X_tr.shape}")
    
    d_input = X_tr.shape[2]
    model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)
    
    model.train()
    for epoch in range(1000):
        optimizer.zero_grad()
        output = model(X_tr)
        loss = nn.MSELoss()(output, y_tr)
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/1000 - Loss: {loss.item():.4f}")
    
    os.makedirs("models", exist_ok=True)
    save_path = "models/sequence_transformer_enhanced.pth"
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
    
    # Enhanced LOOCV with 150 epochs per fold
    preds, acts = train_loocv_enhanced(X_train, y_train, epochs_per_fold=150)
    
    rmse = np.sqrt(np.mean((preds - acts)**2))
    print(f"\n{'='*50}")
    print(f"LOOCV Enhanced RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    # Train final model
    train_final_model_enhanced(X_train, y_train)
