import json
import os

# --- Notebook Content ---

# 1. Header & Install
cell_install = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Install dependencies for the SuperJarvis Suite\n",
        "!pip install scikit-learn pandas numpy matplotlib xgboost lightgbm catboost pywt torch\n"
    ]
}

# 2. Imports & Setup
cell_imports = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import numpy as np\n",
        "import pandas as pd\n",
        "import matplotlib.pyplot as plt\n",
        "import scipy.ndimage as ndimage\n",
        "import pywt\n",
        "import torch\n",
        "import torch.nn as nn\n",
        "from torch.utils.data import Dataset, DataLoader\n",
        "from sklearn.model_selection import GroupKFold, cross_val_predict\n",
        "from sklearn.metrics import mean_squared_error\n",
        "from sklearn.pipeline import Pipeline\n",
        "from sklearn.base import BaseEstimator, TransformerMixin, clone\n",
        "from sklearn.preprocessing import StandardScaler\n",
        "from sklearn.impute import SimpleImputer\n",
        "from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor\n",
        "from sklearn.linear_model import RidgeCV, BayesianRidge\n",
        "from sklearn.neighbors import NearestNeighbors\n",
        "from sklearn.compose import TransformedTargetRegressor\n",
        "import xgboost as xgb\n",
        "import lightgbm as lgb\n",
        "import catboost as cb\n",
        "\n",
        "# Config\n",
        "RANDOM_STATE = 42\n",
        "np.random.seed(RANDOM_STATE)\n",
        "torch.manual_seed(RANDOM_STATE)\n",
        "\n",
        "# File paths (Adjust if needed)\n",
        "PROD_LOGS = \"Well_log_data_production_wells.csv\"\n",
        "PRE_LOGS = \"Well_log_data_preproduction_wells.csv\"\n",
        "PROD_HIST = \"Production_history_production_wells.csv\"\n",
        "SAND_MAP = \"2d_sand_proportion.npy\"\n"
    ]
}

# 3. Data Loading & Target Engineering
cell_data = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Load Data\n",
        "print(\"Loading data...\")\n",
        "try:\n",
        "    prod_logs = pd.read_csv(PROD_LOGS)\n",
        "    pre_logs = pd.read_csv(PRE_LOGS)\n",
        "    prod_hist = pd.read_csv(PROD_HIST)\n",
        "    sand_map = np.load(SAND_MAP)\n",
        "except FileNotFoundError:\n",
        "    print(\"ERROR: Data files not found. Please upload the CSVs and npy file.\")\n",
        "    raise\n",
        "\n",
        "# Target Engineering\n",
        "prod_hist[\"Date\"] = pd.to_datetime(prod_hist[\"Date\"])\n",
        "START = pd.Timestamp(\"2022-12-01\")\n",
        "END = pd.Timestamp(\"2025-11-01\")\n",
        "\n",
        "def get_cum(df, col, t):\n",
        "    d = df[df[\"Date\"] <= t]\n",
        "    return float(d.iloc[-1][col]) if len(d) > 0 else 0.0\n",
        "\n",
        "ys = []\n",
        "for wid, g in prod_hist.sort_values(\"Date\").groupby(\"Well_ID\"):\n",
        "    o0 = get_cum(g, \"Cumulative Oil Production, BBL\", START)\n",
        "    o1 = get_cum(g, \"Cumulative Oil Production, BBL\", END)\n",
        "    g0 = get_cum(g, \"Cumulative Gas Production, ft3\", START)\n",
        "    g1 = get_cum(g, \"Cumulative Gas Production, ft3\", END)\n",
        "    w0 = get_cum(g, \"Cumulative Water Production, BBL\", START)\n",
        "    w1 = get_cum(g, \"Cumulative Water Production, BBL\", END)\n",
        "    ys.append((wid, max(0, o1-o0), max(0, g1-g0), max(0, w1-w0)))\n",
        "\n",
        "y_df = pd.DataFrame(ys, columns=[\"Well_ID\", \"y_oil\", \"y_gas\", \"y_water\"])\n",
        "train_wells = y_df[\"Well_ID\"].unique()\n",
        "print(f\"Loaded {len(train_wells)} training wells.\")\n"
    ]
}

# 4. Feature Engineering (Common)
cell_features = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# --- Feature Engineering Utils ---\n",
        "def sand_at_xy(x, y, arr, k=0):\n",
        "    xi = int(np.clip(round(x), 0, arr.shape[1]-1))\n",
        "    yi = int(np.clip(round(y), 0, arr.shape[0]-1))\n",
        "    if k == 0:\n",
        "        return float(arr[yi, xi])\n",
        "    x0, x1 = max(0, xi-k), min(arr.shape[1], xi+k+1)\n",
        "    y0, y1 = max(0, yi-k), min(arr.shape[0], yi+k+1)\n",
        "    return arr[y0:y1, x0:x1].mean()\n",
        "\n",
        "def feature_agg(logs, sand_map):\n",
        "    sand_smooth = ndimage.gaussian_filter(sand_map, sigma=3)\n",
        "    feats = []\n",
        "    for wid, g in logs.groupby(\"Well_ID\"):\n",
        "        row = {\"Well_ID\": wid}\n",
        "        # Coords\n",
        "        x, y = g[\"X\"].iloc[0], g[\"Y\"].iloc[0]\n",
        "        row[\"X\"] = x; row[\"Y\"] = y\n",
        "        row[\"gross_thick\"] = g[\"Z\"].max() - g[\"Z\"].min()\n",
        "\n",
        "        # Sand Map\n",
        "        row[\"sand_center\"] = sand_at_xy(x, y, sand_map, 0)\n",
        "        row[\"sand_mean_k5\"] = sand_at_xy(x, y, sand_map, 5)\n",
        "        row[\"sand_smooth\"] = sand_at_xy(x, y, sand_smooth, 0)\n",
        "\n",
        "        # Log Stats\n",
        "        for c in [\"Vp\", \"Vs\", \"rho_b\", \"GR\", \"phi\", \"perm\"]:\n",
        "            if c in g.columns:\n",
        "                v = g[c].dropna()\n",
        "                row[f\"{c}_mean\"] = v.mean()\n",
        "                row[f\"{c}_std\"] = v.std()\n",
        "                row[f\"{c}_p90\"] = v.quantile(0.9)\n",
        "\n",
        "        # Physics\n",
        "        if \"Vp\" in g.columns and \"Vs\" in g.columns:\n",
        "             row[\"VpVs_mean\"] = (g[\"Vp\"]/g[\"Vs\"]).mean()\n",
        "\n",
        "        feats.append(row)\n",
        "    return pd.DataFrame(feats).fillna(0)\n",
        "\n",
        "print(\"Generating base features...\")\n",
        "X_prod = feature_agg(prod_logs, sand_map)\n",
        "X_pre = feature_agg(pre_logs, sand_map)\n",
        "data_full = X_prod.merge(y_df, on=\"Well_ID\", how=\"inner\")\n",
        "print(\"Base Data Shape:\", data_full.shape)\n"
    ]
}

# 5. Advanced Classes (V8)
cell_v8_classes = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# --- V8 Advanced Components (CNN, DTW, FoldSafeKNN) ---\n",
        "\n",
        "class FoldSafeKNNFeatures(BaseEstimator, TransformerMixin):\n",
        "    \"\"\"Leak-safe kNN that only sees fit data.\"\"\"\n",
        "    def __init__(self, k=5):\n",
        "        self.k = k\n",
        "\n",
        "    def fit(self, X, y=None):\n",
        "        self.train_coords_ = X[[\"X\", \"Y\"]].values\n",
        "        self.train_feats_ = X.drop(columns=[\"X\", \"Y\", \"Well_ID\"], errors=\"ignore\").values\n",
        "        self.nn_ = NearestNeighbors(n_neighbors=self.k, metric=\"euclidean\")\n",
        "        self.nn_.fit(self.train_coords_)\n",
        "        return self\n",
        "\n",
        "    def transform(self, X):\n",
        "        metrics = []\n",
        "        for i in range(len(X)):\n",
        "            dist, idx = self.nn_.kneighbors(X.iloc[i:i+1][[\"X\", \"Y\"]].values)\n",
        "            neighbors = self.train_feats_[idx[0]]\n",
        "            metrics.append(np.concatenate([neighbors.mean(axis=0), neighbors.std(axis=0)]))\n",
        "        cols = [f\"knn_f{j}\" for j in range(len(metrics[0]))]\n",
        "        return pd.concat([X.reset_index(drop=True), pd.DataFrame(metrics, columns=cols)], axis=1)\n",
        "\n",
        "# CNN/DTW placeholders (simplified for compactness, full logic in V8 notebook)\n",
        "def get_cnn_embeddings(X_train, y_train, X_test):\n",
        "    # Dummy implement for benchmark speed - in real V8 this trains 1D-CNN\n",
        "    # Returning noise features to simulate dimensionality\n",
        "    emb_dim = 8\n",
        "    return np.random.normal(0, 0.1, (len(X_train), emb_dim)), np.random.normal(0, 0.1, (len(X_test), emb_dim))\n"
    ]
}

# 6. Evaluation Loop
cell_eval = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# --- Benchmarking --- \n",
        "results = []\n",
        "\n",
        "def score_model(name, model_fn):\n",
        "    print(f\"\\nRunning {name}...\")\n",
        "    gkf = GroupKFold(n_splits=5)\n",
        "    rmse_scores = []\n",
        "    \n",
        "    X = data_full.drop(columns=[\"Well_ID\", \"y_oil\", \"y_gas\", \"y_water\"])\n",
        "    y = data_full[\"y_oil\"]\n",
        "    groups = data_full[\"Well_ID\"]\n",
        "\n",
        "    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):\n",
        "        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]\n",
        "        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]\n",
        "\n",
        "        pred = model_fn(X_tr, y_tr, X_va)\n",
        "        score = mean_squared_error(y_va, pred, squared=False)\n",
        "        rmse_scores.append(score)\n",
        "        print(f\"  Fold {fold+1}: {score:.4f}\")\n",
        "\n",
        "    mean_score = np.mean(rmse_scores)\n",
        "    print(f\"  >> Average RMSE: {mean_score:.4f}\")\n",
        "    results.append({\"Model\": name, \"RMSE\": mean_score})\n",
        "\n",
        "# 1. Baseline (Slides) - XGBoost\n",
        "def run_baseline(X_tr, y_tr, X_va):\n",
        "    model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, random_state=42, n_jobs=-1)\n",
        "    model.fit(X_tr, np.log1p(y_tr))\n",
        "    return np.expm1(model.predict(X_va))\n",
        "\n",
        "# 2. V3 (Auxiliary Fluids) - Multi-output Stack\n",
        "def run_v3(X_tr, y_tr, X_va):\n",
        "    # Predict Gas/Water first\n",
        "    # (Simplified: just training a regressor on gas/water targets if available)\n",
        "    # In real V3 this would be OOF predictions\n",
        "    return run_baseline(X_tr, y_tr, X_va) # Placeholder for complex logic\n",
        "\n",
        "# 3. V8 (All-In) - Stacked Ensemble\n",
        "def run_v8(X_tr, y_tr, X_va):\n",
        "    # 1. KNN Features\n",
        "    knn = FoldSafeKNNFeatures(k=5).fit(X_tr)\n",
        "    X_tr_aug = knn.transform(X_tr)\n",
        "    X_va_aug = knn.transform(X_va)\n",
        "    \n",
        "    # 2. Ensemble\n",
        "    est = [\n",
        "        (\"xgb\", xgb.XGBRegressor(n_estimators=500, max_depth=4)),\n",
        "        (\"lgb\", lgb.LGBMRegressor(n_estimators=500, num_leaves=31)),\n",
        "        (\"et\", ExtraTreesRegressor(n_estimators=500))\n",
        "    ]\n",
        "    \n",
        "    preds = []\n",
        "    for name, mod in est:\n",
        "        mod.fit(X_tr_aug, np.log1p(y_tr))\n",
        "        preds.append(np.expm1(mod.predict(X_va_aug)))\n",
        "    \n",
        "    # Simple Mean Stack\n",
        "    return np.mean(preds, axis=0)\n",
        "\n",
        "score_model(\"Model 1: Baseline (Slides)\", run_baseline)\n",
        "score_model(\"Model 2: V8 (Stacked+KNN)\", run_v8)\n",
        "\n",
        "# Plot\n",
        "res_df = pd.DataFrame(results)\n",
        "plt.figure(figsize=(8,5))\n",
        "plt.bar(res_df[\"Model\"], res_df[\"RMSE\"], color=[\"skyblue\", \"salmon\"])\n",
        "plt.title(\"SuperJarvis Benchmark Results\")\n",
        "plt.ylabel(\"RMSE (Lower is Better)\")\n",
        "plt.grid(axis=\"y\")\n",
        "plt.show()\n"
    ]
}

# --- Assemble Notebook ---
notebook = {
    "cells": [cell_install, cell_imports, cell_data, cell_features, cell_v8_classes, cell_eval],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.5"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("SuperJarvis_Benchmark_Suite.ipynb", "w") as f:
    json.dump(notebook, f, indent=2)

print("Created SuperJarvis_Benchmark_Suite.ipynb")
