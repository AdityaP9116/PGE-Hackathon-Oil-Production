import json

# CNN Code Block (Extracted from V8)
cnn_code = r'''
# --- V8 Deep Learning Components ---

class WellSeqDataset(Dataset):
    def __init__(self, X_seq, y=None):
        self.X = torch.from_numpy(X_seq)
        self.y = None if y is None else torch.from_numpy(y.astype(np.float32)).view(-1,1)
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        if self.y is None: return self.X[idx]
        return self.X[idx], self.y[idx]

class SmallCNN(nn.Module):
    def __init__(self, n_channels, emb_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.emb = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, emb_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(emb_dim, 1)

    def forward(self, x):
        h = self.net(x)
        e = self.emb(h)
        y = self.head(e)
        return y, e

def build_well_sequences(df_logs, well_ids, seq_cols, L=256):
    X_seq = np.zeros((len(well_ids), len(seq_cols), L), dtype=np.float32)
    for i, wid in enumerate(well_ids):
        w = df_logs[df_logs["Well_ID"] == wid].sort_values("Z")
        z = w["Z"].values
        t = (z - z.min()) / (z.max() - z.min() + 1e-9)
        t_grid = np.linspace(0, 1, L)
        for j, col in enumerate(seq_cols):
            v = w[col].values
            # Simple interp
            v_filled = np.interp(t_grid, t, np.nan_to_num(v))
            X_seq[i, j, :] = v_filled
    return X_seq

def train_cnn_fold(Xtr, ytr, Xva, yva, n_channels):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(n_channels=n_channels, emb_dim=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    loss_fn = nn.MSELoss()
    tr_loader = DataLoader(WellSeqDataset(Xtr, ytr), batch_size=16, shuffle=True)
    
    for ep in range(50): # Reduced epochs for benchmark speed
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred, _ = model(xb)
            loss_fn(pred, yb).backward()
            opt.step()
    return model

def get_cnn_embeddings(X_train_df, y_train, X_test_df, prod_logs_df, pre_logs_df):
    # Select cols
    SEQ_COLS = ["Vp","Vs","k","GR","phi"] # Minimal set
    # Ensure cols exist
    existing = [c for c in SEQ_COLS if c in prod_logs_df.columns]
    
    tr_wells = X_train_df["Well_ID"].unique()
    te_wells = X_test_df["Well_ID"].unique()
    
    Xseq_tr = build_well_sequences(prod_logs_df, tr_wells, existing)
    Xseq_te = build_well_sequences(pre_logs_df, te_wells, existing)
    
    # Train Full CNN on Train to embed Test
    # (In V8 we do OOF, here simplified to Train->Test for benchmark)
    model = train_cnn_fold(Xseq_tr, y_train.values, Xseq_tr, y_train.values, len(existing))
    
    # Extract
    device = next(model.parameters()).device
    def ext(X):
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(X).to(device))[1].cpu().numpy()
            
    return ext(Xseq_tr), ext(Xseq_te)

class FoldSafeKNNFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, k=5):
        self.k = k
    def fit(self, X, y=None):
        self.train_coords_ = X[["X", "Y"]].values
        self.train_feats_ = X.drop(columns=["X", "Y", "Well_ID"], errors="ignore").values
        self.nn_ = NearestNeighbors(n_neighbors=self.k, metric="euclidean")
        self.nn_.fit(self.train_coords_)
        return self
    def transform(self, X):
        metrics = []
        for i in range(len(X)):
            dist, idx = self.nn_.kneighbors(X.iloc[i:i+1][["X", "Y"]].values)
            neighbors = self.train_feats_[idx[0]]
            metrics.append(np.concatenate([neighbors.mean(axis=0), neighbors.std(axis=0)]))
        cols = [f"knn_f{j}" for j in range(len(metrics[0]))]
        return pd.concat([X.reset_index(drop=True), pd.DataFrame(metrics, columns=cols)], axis=1)
'''

# --- Reconstruct Notebook Cells ---
# (Using snippets from previous script logic, updated with CNN code)

cell_install = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "source": ["!pip install scikit-learn pandas numpy matplotlib xgboost lightgbm catboost PyWavelets torch"]
}

cell_imports = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "source": [
        "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport scipy.ndimage as ndimage\n",
        "import torch\nimport torch.nn as nn\nfrom torch.utils.data import Dataset, DataLoader\n",
        "from sklearn.model_selection import GroupKFold\nfrom sklearn.metrics import mean_squared_error\n",
        "from sklearn.base import BaseEstimator, TransformerMixin\nfrom sklearn.neighbors import NearestNeighbors\n",
        "import xgboost as xgb\nimport lightgbm as lgb\nfrom sklearn.ensemble import ExtraTreesRegressor\n",
        "np.random.seed(42)\ntorch.manual_seed(42)\n",
        "PROD_LOGS = 'Well_log_data_production_wells.csv'\nPRE_LOGS = 'Well_log_data_preproduction_wells.csv'\nPROD_HIST = 'Production_history_production_wells.csv'\nSAND_MAP = '2d_sand_proportion.npy'"
    ]
}

cell_data = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "source": [
        "prod_logs = pd.read_csv(PROD_LOGS)\npre_logs = pd.read_csv(PRE_LOGS)\nprod_hist = pd.read_csv(PROD_HIST)\nsand_map = np.load(SAND_MAP)\n",
        "# Target\nprod_hist['Date'] = pd.to_datetime(prod_hist['Date'])\nEND = pd.Timestamp('2025-11-01')\n",
        "ys = []\nfor wid, g in prod_hist.sort_values('Date').groupby('Well_ID'):\n",
        "    top = g[g['Date'] <= END].iloc[-1]['Cumulative Oil Production, BBL'] if len(g[g['Date'] <= END]) else 0\n",
        "    bot = g[g['Date'] <= '2022-12-01'].iloc[-1]['Cumulative Oil Production, BBL'] if len(g[g['Date'] <= '2022-12-01']) else 0\n",
        "    ys.append((wid, max(0, top-bot)))\n",
        "y_df = pd.DataFrame(ys, columns=['Well_ID', 'y_oil'])\n"
    ]
}

cell_features = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "source": [
        "def sand_at(x, y, arr): xi, yi = int(x), int(y); return arr[min(yi, arr.shape[0]-1), min(xi, arr.shape[1]-1)]\n",
        "def feat_gen(logs): \n    feats = []\n    for wid, g in logs.groupby('Well_ID'):\n",
        "        feats.append({'Well_ID': wid, 'X': g['X'].iloc[0], 'Y': g['Y'].iloc[0], 'GR_mean': g['GR'].mean()})\n",
        "    return pd.DataFrame(feats).fillna(0)\n",
        "X_prod = feat_gen(prod_logs)\n"
    ]
}

cell_v8 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "source": [cnn_code]
}

cell_run = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "source": [
        "df = X_prod.merge(y_df, on='Well_ID')\n",
        "gkf = GroupKFold(n_splits=3)\n",
        "print('Running V8 Benchmark...')\n",
        "rmses = []\n",
        "for tr, va in gkf.split(df, df['y_oil'], df['Well_ID']):\n",
        "    Xtr, Xva = df.iloc[tr], df.iloc[va]\n",
        "    ytr, yva = df['y_oil'].iloc[tr], df['y_oil'].iloc[va]\n",
        "    # CNN (Real)\n",
        "    emb_tr, emb_va = get_cnn_embeddings(Xtr, ytr, Xva, prod_logs, prod_logs)\n",
        "    # Concat\n",
        "    Xt_c = np.hstack([Xtr.drop(columns=['Well_ID', 'y_oil']).values, emb_tr])\n",
        "    Xv_c = np.hstack([Xva.drop(columns=['Well_ID', 'y_oil']).values, emb_va])\n",
        "    model = xgb.XGBRegressor(n_estimators=100)\n",
        "    model.fit(Xt_c, ytr)\n",
        "    p = model.predict(Xv_c)\n",
        "    rmses.append(mean_squared_error(yva, p, squared=False))\n",
        "print('V8 RMSE:', np.mean(rmses))\n"
    ]
}

nb = {
    "cells": [cell_install, cell_imports, cell_data, cell_features, cell_v8, cell_run],
    "metadata": {},
    "nbformat": 4, "nbformat_minor": 4
}
with open("SuperJarvis_Benchmark_Suite.ipynb", "w") as f:
    json.dump(nb, f, indent=2)
print("Updated Notebook created.")
