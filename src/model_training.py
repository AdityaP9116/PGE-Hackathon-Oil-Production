import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
import os

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SequenceTransformer(nn.Module):
    def __init__(self, d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1):
        super(SequenceTransformer, self).__init__()
        
        self.d_model = d_model
        
        # Input Embedding
        self.embedding = nn.Linear(d_input, d_model)
        
        # Positional Encoding (Simple Learnable)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model) * 0.1) # Max len 100, safe
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*2, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output Head
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 1)
        
    def forward(self, x):
        # x shape: (Batch, Seq_Len, Features)
        
        # Embed
        x = self.embedding(x) # (Batch, Seq_Len, d_model)
        x = x + self.pos_encoder[:, :x.size(1), :]
        
        # Transform
        x = self.transformer_encoder(x)
        
        # Global Average Pooling
        x = x.mean(dim=1) # (Batch, d_model)
        
        # Head
        x = self.dropout(x)
        out = self.fc(x)
        
        return out.squeeze()


def train_loocv(X_train, y_train, train_wells):
    """
    Performs Leave-One-Out Cross Validation.
    Returns list of trained models and predictions.
    """
    print(f"Starting LOOCV training on device: {device}")
    
    n_samples = len(X_train)
    predictions = []
    actuals = []
    predictions = []
    actuals = []
    
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        # Leave one out
        val_idx = [i]
        train_idx = list(range(n_samples))
        train_idx.pop(i)
        
        X_tr = torch.FloatTensor(X_train[train_idx]).to(device)
        y_tr = torch.FloatTensor(y_train[train_idx]).to(device)
        
        X_val = torch.FloatTensor(X_train[val_idx]).to(device)
        # y_val is just for checking
        
        # Init Model
        # Features dim
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Train Loop (Short epochs for demo/speed, increase for real)
        model.train()
        for epoch in range(100): # 100 epochs per fold
            optimizer.zero_grad()
            output = model(X_tr)
            loss = criterion(output, y_tr)
            loss.backward()
            optimizer.step()
            
        # Eval
        model.eval()
        with torch.no_grad():
            pred = model(X_val).item()
            
        predictions.append(pred)
        actuals.append(y_train[i])
        
        # No saving individual folds
        # torch.save(model.state_dict(), os.path.join(models_dir, f"model_fold_{i}.pth"))
        
        if (i+1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Pred: {pred:.2f}, Actual: {y_train[i]:.2f}")
            
    return np.array(predictions), np.array(actuals)

def train_final_model(X_train, y_train):
    """
    Trains one final model on ALL data for submission.
    """
    print("Training final model on all data...")
    X_tr = torch.FloatTensor(X_train).to(device)
    y_tr = torch.FloatTensor(y_train).to(device)
    
    d_input = X_tr.shape[2]
    model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device) # Slightly larger
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(300): # More epochs for final
        optimizer.zero_grad()
        output = model(X_tr)
        loss = nn.MSELoss()(output, y_tr)
        loss.backward()
        optimizer.step()
        
    # Ensure models dir exists
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/sequence_transformer_v1.pth")
    print("Saved models/sequence_transformer_v1.pth")
    return model

if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
        train_wells = meta["train_wells"]
        
    # Validation Phase
    preds, acts = train_loocv(X_train, y_train, train_wells)
    
    # Validation Score
    rmse = np.sqrt(np.mean((preds - acts)**2))
    print(f"\nLOOCV RMSE: {rmse:.2f}")
    
    # Final Model Training
    train_final_model(X_train, y_train)
