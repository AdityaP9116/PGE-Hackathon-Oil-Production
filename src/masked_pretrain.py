"""
Masked Sequence Pretraining for Well Logs
==========================================
Phase 1: Self-supervised pretraining by reconstructing masked depth intervals.
"""

import torch
import torch.nn as nn
import numpy as np
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class MaskedTransformerEncoder(nn.Module):
    """Transformer encoder with reconstruction head for masked pretraining."""
    
    def __init__(self, d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        
        # Input projection
        self.input_proj = nn.Linear(d_input, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, d_model) * 0.02)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Reconstruction head (back to input dimension)
        self.reconstruction_head = nn.Linear(d_model, d_input)
        
    def forward(self, x, return_embeddings=False):
        # x: (batch, seq_len, d_input)
        seq_len = x.shape[1]
        
        # Project to model dimension
        x = self.input_proj(x)
        
        # Add positional encoding
        x = x + self.pos_encoding[:, :seq_len, :]
        
        # Transformer
        embeddings = self.transformer(x)
        
        if return_embeddings:
            return embeddings
        
        # Reconstruct
        reconstructed = self.reconstruction_head(embeddings)
        return reconstructed

def mask_sequences(X, mask_ratio=0.15):
    """
    Randomly mask depth intervals in the sequences.
    
    Args:
        X: Input tensor (batch, seq_len, features)
        mask_ratio: Fraction of depth intervals to mask
        
    Returns:
        X_masked: Input with masked positions zeroed out
        mask: Boolean mask indicating which positions were masked
    """
    batch_size, seq_len, n_features = X.shape
    
    # Create mask (True = masked)
    mask = torch.rand(batch_size, seq_len) < mask_ratio
    mask = mask.to(X.device)
    
    # Zero out masked positions
    X_masked = X.clone()
    mask_expanded = mask.unsqueeze(-1).expand(-1, -1, n_features)
    X_masked[mask_expanded] = 0.0
    
    return X_masked, mask

def pretrain(X_train, epochs=2000, mask_ratio=0.15, lr=0.001):
    """
    Self-supervised pretraining via masked reconstruction.
    """
    print(f"Starting Masked Pretraining on device: {device}")
    print(f"Data shape: {X_train.shape}")
    print(f"Mask ratio: {mask_ratio}, Epochs: {epochs}")
    
    X = torch.FloatTensor(X_train).to(device)
    
    d_input = X.shape[2]
    model = MaskedTransformerEncoder(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Mask random positions
        X_masked, mask = mask_sequences(X, mask_ratio=mask_ratio)
        
        # Reconstruct
        X_reconstructed = model(X_masked)
        
        # Loss only on masked positions
        mask_expanded = mask.unsqueeze(-1).expand(-1, -1, d_input)
        
        if mask_expanded.sum() > 0:
            loss = nn.MSELoss()(X_reconstructed[mask_expanded], X[mask_expanded])
        else:
            loss = nn.MSELoss()(X_reconstructed, X)
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        if (epoch + 1) % 200 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Reconstruction Loss: {loss.item():.6f}")
    
    # Save pretrained encoder
    os.makedirs("models", exist_ok=True)
    save_path = "models/pretrained_encoder.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\nSaved pretrained encoder to {save_path}")
    
    return model

if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    print(f"Loaded X_train: {X_train.shape}")
    
    # Pretrain
    pretrain(X_train, epochs=2000, mask_ratio=0.15)
