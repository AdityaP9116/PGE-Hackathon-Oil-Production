"""
Train ExtraTrees with Sand Map Features
=======================================
Integrates '2d_sand_proportion.npy' features into the optimized model.
Found that 'sand_map' features improved RMSE by ~10% in previous work.

Sand Map Logic:
- Indexing: sand_map[Y, X] (Verified)
- Features:
  1. sand_map (value at well location)
  2. sand_map_nbh_mean (mean of 3x3 neighborhood)

Base Model: ExtraTreesRegressor (n_est=800, max_feat=0.6)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import json
import os
import time

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def facies_entropy(proportions: np.ndarray) -> float:
    p = proportions[proportions > 0]
    if len(p) == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def well_features(well_df: pd.DataFrame) -> dict:
    row = {}
    id_cols = {'Well_ID', 'X', 'Y', 'Z'}
    num_cols = [c for c in well_df.columns if c not in id_cols and pd.api.types.is_numeric_dtype(well_df[c])]
    
    # Coordinates
    if 'X' in well_df.columns:
        row['X'] = float(well_df['X'].iloc[0])
    if 'Y' in well_df.columns:
        row['Y'] = float(well_df['Y'].iloc[0])
    
    # Z stats
    if 'Z' in well_df.columns:
        row['Z_min'] = float(well_df['Z'].min())
        row['Z_max'] = float(well_df['Z'].max())
        row['gross_thickness'] = float(well_df['Z'].max() - well_df['Z'].min() + 1.0)
    
    # Facies
    if 'facies' in well_df.columns:
        fac = well_df['facies'].dropna().astype(int)
        if len(fac) > 0:
            vals = fac.value_counts(normalize=True).sort_index()
            for k, v in vals.items():
                row[f'facies_prop_{k}'] = float(v)
            row['facies_mode'] = int(fac.mode().iloc[0])
            row['facies_entropy'] = facies_entropy(vals.values)
            row['dominant_facies_prop'] = float(vals.max())
            row['n_facies_types'] = len(vals)
    
    # Numeric Log Stats
    for c in num_cols:
        s = well_df[c].astype(float)
        valid = s.dropna()
        if len(valid) == 0:
            continue
        row[f'{c}_mean'] = float(valid.mean())
        row[f'{c}_std'] = float(valid.std())
        row[f'{c}_min'] = float(valid.min())
        row[f'{c}_max'] = float(valid.max())
        row[f'{c}_p10'] = float(np.percentile(valid, 10))
        row[f'{c}_p50'] = float(np.percentile(valid, 50))
        row[f'{c}_p90'] = float(np.percentile(valid, 90))
        mean_val = row[f'{c}_mean']
        if abs(mean_val) > 1e-9:
            row[f'{c}_cv'] = float(row[f'{c}_std'] / abs(mean_val))
        else:
            row[f'{c}_cv'] = 0.0
        row[f'{c}_range'] = row[f'{c}_max'] - row[f'{c}_min']
        row[f'{c}_iqr'] = float(np.percentile(valid, 75) - np.percentile(valid, 25))
    
    # Interaction Features
    if 'phi_mean' in row and 'perm_mean' in row:
        row['phi_x_perm_mean'] = row['phi_mean'] * row['perm_mean']
    if 'phi_mean' in row and 'gross_thickness' in row:
        row['phi_x_thickness'] = row['phi_mean'] * row['gross_thickness']
    if 'perm_mean' in row and 'gross_thickness' in row:
        row['perm_x_thickness'] = row['perm_mean'] * row['gross_thickness']
    
    # Net Pay
    if 'phi' in num_cols:
        phi_vals = well_df['phi'].dropna().reset_index(drop=True)
        if len(phi_vals) > 0:
            pay_mask = (phi_vals > 0.05).values
            row['net_pay_count'] = int(pay_mask.sum())
            row['net_pay_fraction'] = float(pay_mask.sum() / len(phi_vals))
            if pay_mask.sum() > 0 and 'perm' in num_cols:
                perm_vals = well_df['perm'].dropna().reset_index(drop=True)
                if len(perm_vals) == len(phi_vals):
                    row['pay_zone_perm_mean'] = float(perm_vals.values[pay_mask].mean())
                    row['pay_zone_phi_mean'] = float(phi_vals.values[pay_mask].mean())
    return row


def extract_sand_features(row, sand_map):
    """Extract sand map value and neighborhood mean at (Y, X)."""
    try:
        x_idx = int(row.get('X', -1))
        y_idx = int(row.get('Y', -1))
        
        # Valid range check (sand_map is 200x200)
        if 0 <= x_idx < sand_map.shape[1] and 0 <= y_idx < sand_map.shape[0]:
            # Direct value (using verified [Y, X] indexing)
            val = sand_map[y_idx, x_idx]
            
            # Neighborhood mean (3x3)
            y_min = max(0, y_idx - 1)
            y_max = min(sand_map.shape[0], y_idx + 2)
            x_min = max(0, x_idx - 1)
            x_max = min(sand_map.shape[1], x_idx + 2)
            
            nbh = sand_map[y_min:y_max, x_min:x_max]
            nbh_mean = np.mean(nbh)
            
            return val, nbh_mean
        else:
            return np.nan, np.nan
    except:
        return np.nan, np.nan


def create_well_features_df(logs_df: pd.DataFrame, sand_map: np.ndarray = None) -> pd.DataFrame:
    features = []
    for well_id, group in logs_df.groupby('Well_ID'):
        row = {'Well_ID': well_id}
        
        # Base well features
        row.update(well_features(group))
        
        # Sand Map Features
        if sand_map is not None:
            s_val, s_mean = extract_sand_features(row, sand_map)
            row['sand_map'] = float(s_val)
            row['sand_map_nbh_mean'] = float(s_mean)
            
        features.append(row)
    return pd.DataFrame(features)


def get_target(prod_hist_df: pd.DataFrame) -> pd.DataFrame:
    prod_hist_df = prod_hist_df.copy()
    prod_hist_df['Date'] = pd.to_datetime(prod_hist_df['Date'])
    START = pd.Timestamp('2022-12-01')
    END = pd.Timestamp('2025-11-01')
    oil_col = 'Cumulative Oil Production, BBL'
    
    def cum_at_or_before(df, t):
        d = df[df['Date'] <= t]
        if len(d) == 0:
            return 0.0
        return float(d.iloc[-1][oil_col])
    
    ys = []
    for wid, g in prod_hist_df.sort_values('Date').groupby('Well_ID'):
        start_cum = cum_at_or_before(g, START)
        end_cum = cum_at_or_before(g, END)
        ys.append({'Well_ID': wid, 'y_3yr_cum_oil': max(0.0, end_cum - start_cum)})
    return pd.DataFrame(ys)


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


if __name__ == "__main__":
    # Base 40 features + New Sand Map features
    BASE_FEATURES = [
        'Vp_p50', 'perm_p50', 'rho_b_p50', 'perm_mean', 'phi_x_perm_mean',
        'SI_p50', 'facies_mode', 'AI_p50', 'perm_x_thickness', 'Ksat_p50',
        'phi_p50', 'Gsat_p50', 'phi_mean', 'phi_x_thickness', 'Y',
        'perm_p10', 'Vs_p50', 'Gdry_p50', 'perm_iqr', 'rho_b_mean',
        'AI_p10', 'AI_mean', 'Kdry_p50', 'Vp_mean', 'Vp_p10',
        'facies_mean', 'phi_iqr', 'Gdry_iqr', 'Kf_p50', 'Kf_mean',
        'rho_b_p10', 'Vs_iqr', 'AI_min', 'GR_iqr', 'phi_p90',
        'Ksat_mean', 'SI_iqr', 'Vp_min', 'Gsat_iqr', 'Ksat_min'
    ]
    
    NEW_FEATURES = ['sand_map', 'sand_map_nbh_mean']
    FINAL_FEATURE_LIST = BASE_FEATURES + NEW_FEATURES
    
    # Optimized Params
    PARAMS = {
        'n_estimators': 800,
        'min_samples_leaf': 1,
        'min_samples_split': 2,
        'max_features': 0.6,
        'max_depth': None,
        'bootstrap': False,
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    }
    
    print("Loading data...")
    prod_logs = pd.read_csv('Well_log_data_production_wells.csv')
    prod_hist = pd.read_csv('Production_history_production_wells.csv')
    
    print("Loading Sand Map...")
    try:
        sand_map = np.load('2d_sand_proportion.npy')
        print(f"Sand Map Loaded: {sand_map.shape}")
    except FileNotFoundError:
        print("Error: 2d_sand_proportion.npy not found!")
        exit(1)
    
    print("Creating features (with Sand Map integration)...")
    X_prod = create_well_features_df(prod_logs, sand_map)
    y_df = get_target(prod_hist)
    data = X_prod.merge(y_df, on='Well_ID', how='inner')
    
    target = 'y_3yr_cum_oil'
    
    # Filter features that exist
    available_features = [f for f in FINAL_FEATURE_LIST if f in data.columns]
    print(f"Using {len(available_features)} features (Target: 42 including sand map)")
    
    X = data[available_features].copy()
    y = data[target].values
    groups = data['Well_ID'].values
    
    # -------------------------------------------------------------
    # 1. EVALUATE PERFORMANCE (Cross-Validation)
    # -------------------------------------------------------------
    print("\nRunning Cross-Validation to verify improvement...")
    
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', ExtraTreesRegressor(**PARAMS))
    ])
    
    gkf = GroupKFold(n_splits=5)
    
    start_time = time.time()
    cv_preds = cross_val_predict(model, X, y, cv=gkf, groups=groups, n_jobs=-1)
    cv_rmse = rmse_score(y, cv_preds)
    cv_r2 = r2_score(y, cv_preds)
    
    print(f"\nResults with Sand Map:")
    print(f"RMSE: {cv_rmse/1e6:.3f}M BBL")
    print(f"R2:   {cv_r2:.4f}")
    
    # -------------------------------------------------------------
    # 2. TRAIN AND SAVE FINAL MODEL
    # -------------------------------------------------------------
    print("\nTraining final model on full dataset...")
    model.fit(X, y)
    
    os.makedirs('saved_models', exist_ok=True)
    model_path = 'saved_models/extratrees_sandmap_tuned.joblib'
    joblib.dump(model, model_path)
    
    metadata = {
        'n_features': len(available_features),
        'features': available_features,
        'hyperparameters': PARAMS,
        'cv_rmse': cv_rmse,
        'cv_r2': cv_r2,
        'sand_map_included': True
    }
    
    with open('saved_models/model_sandmap_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Model saved to {model_path}")
