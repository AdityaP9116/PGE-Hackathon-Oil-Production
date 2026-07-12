"""
Weighted Loss Training - Focus on High Producers
=================================================
Up-weights samples with extreme production values (high producers)
to improve model's ability to predict these outliers.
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


def compute_sample_weights(y, boost_factor=3.0):
    """
    Compute sample weights based on production values.
    High producers (upper quartile) and low producers (lower quartile) get higher weights.
    
    Args:
        y: Target values (scaled production)
        boost_factor: How much to boost extreme samples (default 3x)
    
    Returns:
        weights: Sample weights
    """
    weights = np.ones(len(y))
    
    # Get quartiles
    q25 = np.percentile(y, 25)
    q75 = np.percentile(y, 75)
    
    # Boost extreme values
    high_mask = y > q75  # Top quartile (high producers)
    low_mask = y < q25   # Bottom quartile (poor producers)
    
    weights[high_mask] = boost_factor  # Boost high producers
    weights[low_mask] = boost_factor * 0.5  # Moderate boost for low producers
    
    # Normalize weights to sum to len(y)
    weights = weights * len(y) / weights.sum()
    
    print(f"Weights: {np.sum(high_mask)} high producers boosted {boost_factor}x")
    print(f"         {np.sum(low_mask)} low producers boosted {boost_factor*0.5}x")
    print(f"         {np.sum(~high_mask & ~low_mask)} average producers weight=1x")
    
    return weights


def weighted_mse_loss(predictions, targets, weights):
    """Weighted MSE loss."""
    squared_errors = (predictions - targets) ** 2
    weighted_loss = (squared_errors * weights).mean()
    return weighted_loss


def train_loocv_weighted(X_train, y_train, boost_factor=3.0):
    """
    LOOCV with weighted loss (same settings as best model).
    """
    print(f"Starting LOOCV (Weighted Loss, boost={boost_factor}x) on device: {device}")
    print(f"Architecture: d_model=32, num_layers=2 (same as best model)")
    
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
        
        # Compute sample weights (only print on first fold)
        if i == 0:
            weights = compute_sample_weights(y_tr_aug, boost_factor=boost_factor)
        else:
            weights = compute_sample_weights.__wrapped__(y_tr_aug, boost_factor=boost_factor) if hasattr(compute_sample_weights, '__wrapped__') else _compute_weights_silent(y_tr_aug, boost_factor)
        
        X_tr = torch.FloatTensor(X_tr_aug).to(device)
        y_tr = torch.FloatTensor(y_tr_aug).to(device)
        weights_tr = torch.FloatTensor(weights).to(device)
        
        # Same small architecture as best model
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Same 50 epochs as best model
        model.train()
        for epoch in range(50):
            optimizer.zero_grad()
            output = model(X_tr)
            loss = weighted_mse_loss(output, y_tr, weights_tr)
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


def _compute_weights_silent(y, boost_factor):
    """Silent version of compute_sample_weights."""
    weights = np.ones(len(y))
    q25 = np.percentile(y, 25)
    q75 = np.percentile(y, 75)
    weights[y > q75] = boost_factor
    weights[y < q25] = boost_factor * 0.5
    weights = weights * len(y) / weights.sum()
    return weights


def train_final_model_weighted(X_train, y_train, boost_factor=3.0):
    """Train final model with weighted loss."""
    print("\nTraining final weighted model...")
    
    X_aug, y_aug = augment_data(X_train, y_train, num_augments=10, noise_level=0.05)
    
    # Compute weights
    weights = compute_sample_weights(y_aug, boost_factor=boost_factor)
    
    X_tr = torch.FloatTensor(X_aug).to(device)
    y_tr = torch.FloatTensor(y_aug).to(device)
    weights_tr = torch.FloatTensor(weights).to(device)
    
    print(f"Final Dataset Shape: {X_tr.shape}")
    
    # Larger model for final training (same as best)
    d_input = X_tr.shape[2]
    model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(1000):
        optimizer.zero_grad()
        output = model(X_tr)
        loss = weighted_mse_loss(output, y_tr, weights_tr)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/1000 - Weighted Loss: {loss.item():.4f}")
    
    os.makedirs("models", exist_ok=True)
    save_path = "models/sequence_transformer_weighted.pth"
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
    
    # Boost factor: how much to emphasize high producers
    # 3.0 = high producers count 3x as much as average producers
    boost_factor = 3.0
    
    # LOOCV with weighted loss
    preds, acts = train_loocv_weighted(X_train, y_train, boost_factor=boost_factor)
    
    rmse = np.sqrt(np.mean((preds - acts)**2))
    print(f"\n{'='*50}")
    print(f"LOOCV Weighted (boost={boost_factor}x) RMSE: {rmse:.4f}")
    print(f"{'='*50}")
    
    # Analyze high producer performance specifically
    high_producer_mask = acts > np.percentile(acts, 75)
    high_producer_rmse = np.sqrt(np.mean((preds[high_producer_mask] - acts[high_producer_mask])**2))
    print(f"High Producer RMSE: {high_producer_rmse:.4f}")
    
    # Train final model
    train_final_model_weighted(X_train, y_train, boost_factor=boost_factor)
