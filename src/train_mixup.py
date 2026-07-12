import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import sys

sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'src'))

try:
    from src.augmentation import combined_augment
except ImportError:
    from augmentation import combined_augment

from src.model_training import SequenceTransformer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_loocv_mixup(X_train, y_train, train_wells):
    """LOOCV with Mixup + Noise Augmentation."""
    print(f"Starting LOOCV training (Mixup+Noise) on device: {device}")
    
    n_samples = len(X_train)
    predictions = []
    actuals = []
    
    for i in range(n_samples):
        # Leave one out
        mask = np.ones(n_samples, dtype=bool)
        mask[i] = False
        
        X_tr_real = X_train[mask]
        y_tr_real = y_train[mask]
        X_val = X_train[i:i+1]
        y_val = y_train[i]
        
        # Combined Augmentation (Noise + Mixup)
        X_tr_aug, y_tr_aug = combined_augment(
            X_tr_real, y_tr_real, 
            noise_augments=5, mixup_augments=5,
            noise_level=0.05, alpha=0.4
        )
        
        X_tr = torch.FloatTensor(X_tr_aug).to(device)
        y_tr = torch.FloatTensor(y_tr_aug).to(device)
        X_v = torch.FloatTensor(X_val).to(device)
        
        # Train model
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        for epoch in range(50):
            optimizer.zero_grad()
            output = model(X_tr)
            loss = nn.MSELoss()(output, y_tr)
            loss.backward()
            optimizer.step()
        
        # Predict
        model.eval()
        with torch.no_grad():
            pred = model(X_v).item()
        
        predictions.append(pred)
        actuals.append(y_val)
        
        if (i + 1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Pred: {pred:.2f}, Actual: {y_val:.2f}")
            
    return np.array(predictions), np.array(actuals)

def train_final_model_mixup(X_train, y_train):
    """Train final model with Mixup + Noise Augmentation."""
    print("\nTraining final Mixup model...")
    
    # Combined Augmentation
    X_aug, y_aug = combined_augment(
        X_train, y_train,
        noise_augments=5, mixup_augments=5,
        noise_level=0.05, alpha=0.4
    )
    
    X_tr = torch.FloatTensor(X_aug).to(device)
    y_tr = torch.FloatTensor(y_aug).to(device)
    
    print(f"Final Mixup Dataset Shape: {X_tr.shape}")
    
    d_input = X_tr.shape[2]
    model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(1000):
        optimizer.zero_grad()
        output = model(X_tr)
        loss = nn.MSELoss()(output, y_tr)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/1000 - Loss: {loss.item():.4f}")
    
    os.makedirs("models", exist_ok=True)
    save_path = "models/sequence_transformer_mixup.pth"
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
    
    # LOOCV Validation
    preds, acts = train_loocv_mixup(X_train, y_train, train_wells)
    rmse = np.sqrt(np.mean((preds - acts)**2))
    print(f"\n{'='*50}")
    print(f"LOOCV Mixup RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    # Train Final Model
    train_final_model_mixup(X_train, y_train)
