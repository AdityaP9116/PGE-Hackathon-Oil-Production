"""
Feature Check - Verify what's in X_train.npy
=============================================
"""

import numpy as np
import pandas as pd
import pickle

# Load X_train
X_train = np.load("X_train.npy")
print(f"X_train shape: {X_train.shape}")
print(f"Sample from first well, first depth: {X_train[0, 0, :]}")

# Load metadata
with open("pipeline_metadata.pkl", "rb") as f:
    meta = pickle.load(f)
print(f"\nMetadata keys: {list(meta.keys())}")

# Check if feature names are saved
if 'feature_names' in meta:
    print(f"\nFeature names: {meta['feature_names']}")
else:
    print("\nNo feature names saved in metadata.")

# Load raw CSV to compare
df_logs = pd.read_csv("Well_log_data_production_wells.csv")
print(f"\nRaw CSV columns: {df_logs.columns.tolist()}")
print(f"\nNumber of columns in raw CSV: {len(df_logs.columns)}")

# Feature columns (excluding Well_ID, X, Y)
feature_cols = [c for c in df_logs.columns if c not in ['Well_ID', 'X', 'Y']]
print(f"\nExpected feature columns: {len(feature_cols)}")
print(f"Feature column names: {feature_cols}")

# Check for phi and perm
print(f"\n'phi' in columns: {'phi' in df_logs.columns}")
print(f"'perm' in columns: {'perm' in df_logs.columns}")
print(f"'facies' in columns: {'facies' in df_logs.columns}")

# Check actual number of features in X_train
print(f"\nActual features in X_train: {X_train.shape[2]}")
print(f"Expected from CSV: {len(feature_cols) + 1}")  # +1 for Sand_Prop
