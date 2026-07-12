"""
Fine-tuning Pretrained Transformer for Production Prediction
=============================================================
Phase 2: Load pretrained encoder weights and fine-tune for regression.
"""

import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import sys

sys.path.append(os.getcwd())

# Import the pretrained encoder architecture
from src.masked_pretrain import MaskedTransformerEncoder

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PretrainedTransformer(nn.Module):
    """Transformer with pretrained encoder + regression head."""
    
    def __init__(self, d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2):
        super().__init__()
        
        # Use the same encoder architecture
        self.encoder = MaskedTransformerEncoder(
            d_input=d_input, d_model=d_model, nhead=nhead, 
            num_layers=num_layers, dropout=dropout
        )
        
        # New regression head (replaces reconstruction head)
        self.regression_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # Get encoder embeddings
        embeddings = self.encoder(x, return_embeddings=True)
        
        # Global average pooling
        pooled = embeddings.mean(dim=1)
        
        # Regression
        output = self.regression_head(pooled).squeeze(-1)
        return output
    
    def load_pretrained(self, pretrained_path):
        """Load pretrained encoder weights."""
        pretrained_state = torch.load(pretrained_path, map_location=device)
        
        # Load only encoder weights (not reconstruction head)
        encoder_state = {k: v for k, v in pretrained_state.items() 
                         if not k.startswith('reconstruction_head')}
        
        self.encoder.load_state_dict(encoder_state, strict=False)
        print(f"Loaded pretrained weights from {pretrained_path}")

def train_loocv_pretrained(X_train, y_train, pretrained_path):
    """LOOCV with pretrained encoder."""
    print(f"Starting LOOCV (Pretrained) on device: {device}")
    
    n_samples = len(X_train)
    predictions = []
    actuals = []
    
    for i in range(n_samples):
        # Leave one out
        mask = np.ones(n_samples, dtype=bool)
        mask[i] = False
        
        X_tr = torch.FloatTensor(X_train[mask]).to(device)
        y_tr = torch.FloatTensor(y_train[mask]).to(device)
        X_val = torch.FloatTensor(X_train[i:i+1]).to(device)
        y_val = y_train[i]
        
        # Create model with pretrained weights
        d_input = X_tr.shape[2]
        model = PretrainedTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
        model.load_pretrained(pretrained_path)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)  # Lower LR for fine-tuning
        
        # Fine-tune
        model.train()
        for epoch in range(100):
            optimizer.zero_grad()
            output = model(X_tr)
            loss = nn.MSELoss()(output, y_tr)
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

def train_final_pretrained(X_train, y_train, pretrained_path):
    """Train final model with pretrained weights + augmentation."""
    print("\nTraining final pretrained model...")
    
    # Import augmentation
    try:
        from src.augmentation import augment_data
    except ImportError:
        from augmentation import augment_data
    
    # Augment
    X_aug, y_aug = augment_data(X_train, y_train, num_augments=10, noise_level=0.05)
    
    X_tr = torch.FloatTensor(X_aug).to(device)
    y_tr = torch.FloatTensor(y_aug).to(device)
    
    print(f"Final Dataset Shape: {X_tr.shape}")
    
    d_input = X_tr.shape[2]
    model = PretrainedTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
    model.load_pretrained(pretrained_path)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)
    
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
    
    save_path = "models/sequence_transformer_pretrained.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Saved {save_path}")
    
    return model

if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
        train_wells = meta["train_wells"]
    
    print(f"Loaded X_train: {X_train.shape}")
    print(f"Loaded y_train: {y_train.shape}")
    
    pretrained_path = "models/pretrained_encoder.pth"
    
    # Check if pretrained model exists
    if not os.path.exists(pretrained_path):
        print("ERROR: Pretrained encoder not found!")
        print("Run `python src/masked_pretrain.py` first.")
        exit(1)
    
    # LOOCV Validation
    preds, acts = train_loocv_pretrained(X_train, y_train, pretrained_path)
    rmse = np.sqrt(np.mean((preds - acts)**2))
    print(f"\n{'='*50}")
    print(f"LOOCV Pretrained RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    # Train Final Model
    train_final_pretrained(X_train, y_train, pretrained_path)
