import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
import os
import sys

# Add src to path
# Add current directory to path
sys.path.append(os.getcwd())
# Add src directory explicitly
sys.path.append(os.path.join(os.getcwd(), 'src'))

try:
    from src.augmentation import augment_data
except ImportError:
    try:
        from augmentation import augment_data
    except ImportError:
        # Last ditch effort for weird Colab paths
        sys.path.append('/content/src')
        from augmentation import augment_data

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


def train_loocv_augmented(X_train, y_train, train_wells):
    """
    Performs Leave-One-Out Cross Validation with Data Augmentation.
    Augments ONLY the training fold.
    """
    print(f"Starting LOOCV training (Augmented) on device: {device}")
    
    n_samples = len(X_train)
    predictions = []
    actuals = []
    
    criterion = nn.MSELoss()
    
    for i in range(n_samples):
        # Leave one out
        val_idx = [i]
        train_idx = list(range(n_samples))
        train_idx.pop(i)
        
        # Get Real Data Split
        X_tr_real = X_train[train_idx]
        y_tr_real = y_train[train_idx]
        
        X_val = torch.FloatTensor(X_train[val_idx]).to(device)
        # y_val is just for checking
        
        # AUGMENTATION STEP
        # We augment the 70 training wells -> 700+
        X_tr_aug, y_tr_aug = augment_data(X_tr_real, y_tr_real, num_augments=10, noise_level=0.05)
        
        X_tr = torch.FloatTensor(X_tr_aug).to(device)
        y_tr = torch.FloatTensor(y_tr_aug).to(device)
        
        # Init Model
        d_input = X_tr.shape[2]
        model = SequenceTransformer(d_input=d_input, d_model=32, nhead=4, num_layers=2, dropout=0.1).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Train Loop
        # 10x more data, so we can run fewer epochs per fold or same? 
        # Let's run 50 epochs since dataset is 10x larger (equivalent to 500 old epochs steps)
        model.train()
        for epoch in range(50): 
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
        
        if (i+1) % 10 == 0:
            print(f"Fold {i+1}/{n_samples} - Pred: {pred:.2f}, Actual: {y_train[i]:.2f}")
            
    return np.array(predictions), np.array(actuals)

def train_final_model_augmented(X_train, y_train):
    """
    Trains one final model on ALL data + Augmentation for submission.
    """
    print("Training final augmented model...")
    
    # Augment All 71 Wells
    X_aug, y_aug = augment_data(X_train, y_train, num_augments=10, noise_level=0.05)
    
    X_tr = torch.FloatTensor(X_aug).to(device)
    y_tr = torch.FloatTensor(y_aug).to(device)
    
    print(f"Final Augmented Dataset Shape: {X_tr.shape}")
    
    d_input = X_tr.shape[2]
    # Increase capacity slightly?
    # Keeping same architecture for now to avoid drift, just longer training.
    model = SequenceTransformer(d_input=d_input, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device) 
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    # 1000 Epochs as requested
    for epoch in range(1000): 
        optimizer.zero_grad()
        output = model(X_tr)
        loss = nn.MSELoss()(output, y_tr)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 100 == 0:
            print(f"Epoch {epoch+1}/1000 - Loss: {loss.item():.4f}")
        
    # Ensure models dir exists
    os.makedirs("models", exist_ok=True)
    save_path = "models/sequence_transformer_augmented.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Saved {save_path}")
    return model

if __name__ == "__main__":
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
        train_wells = meta["train_wells"]
        
    # Validation Phase
    preds, acts = train_loocv_augmented(X_train, y_train, train_wells)
    
    # Validation Score
    rmse = np.sqrt(np.mean((preds - acts)**2))
    print(f"\nLOOCV Augmented RMSE: {rmse:.2f}")
    
    # Final Model Training
    train_final_model_augmented(X_train, y_train)
