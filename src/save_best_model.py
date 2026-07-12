"""
Save Best ExtraTrees Model
==========================
Trains the optimized ExtraTrees model with 40 best features and saves it.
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

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def facies_entropy(proportions: np.ndarray) -> float:
    """Calculate Shannon entropy of facies proportions."""
    p = proportions[proportions > 0]
    if len(p) == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def well_features(well_df: pd.DataFrame) -> dict:
    """Extract comprehensive features from a single well's log data."""
    row = {}
    
    id_cols = {'Well_ID', 'X', 'Y', 'Z'}
    num_cols = [c for c in well_df.columns if c not in id_cols and pd.api.types.is_numeric_dtype(well_df[c])]
    
    if 'X' in well_df.columns:
        row['X'] = float(well_df['X'].iloc[0])
    if 'Y' in well_df.columns:
        row['Y'] = float(well_df['Y'].iloc[0])
    
    if 'Z' in well_df.columns:
        row['Z_min'] = float(well_df['Z'].min())
        row['Z_max'] = float(well_df['Z'].max())
        row['gross_thickness'] = float(well_df['Z'].max() - well_df['Z'].min() + 1.0)
    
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
    
    if 'phi_mean' in row and 'perm_mean' in row:
        row['phi_x_perm_mean'] = row['phi_mean'] * row['perm_mean']
    if 'phi_mean' in row and 'gross_thickness' in row:
        row['phi_x_thickness'] = row['phi_mean'] * row['gross_thickness']
    if 'perm_mean' in row and 'gross_thickness' in row:
        row['perm_x_thickness'] = row['perm_mean'] * row['gross_thickness']
    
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


def create_well_features_df(logs_df: pd.DataFrame) -> pd.DataFrame:
    """Process all wells and create feature dataframe."""
    features = []
    for well_id, group in logs_df.groupby('Well_ID'):
        row = {'Well_ID': well_id}
        row.update(well_features(group))
        features.append(row)
    return pd.DataFrame(features)


def get_target(prod_hist_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate 3-year cumulative oil production increment."""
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


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


if __name__ == "__main__":
    # Best features (top 40 from feature selection)
    BEST_FEATURES = [
        'Vp_p50', 'perm_p50', 'rho_b_p50', 'perm_mean', 'phi_x_perm_mean',
        'SI_p50', 'facies_mode', 'AI_p50', 'perm_x_thickness', 'Ksat_p50',
        'phi_p50', 'Gsat_p50', 'phi_mean', 'phi_x_thickness', 'Y',
        'perm_p10', 'Vs_p50', 'Gdry_p50', 'perm_iqr', 'rho_b_mean',
        'AI_p10', 'AI_mean', 'Kdry_p50', 'Vp_mean', 'Vp_p10',
        'facies_mean', 'phi_iqr', 'Gdry_iqr', 'Kf_p50', 'Kf_mean',
        'rho_b_p10', 'Vs_iqr', 'AI_min', 'GR_iqr', 'phi_p90',
        'Ksat_mean', 'SI_iqr', 'Vp_min', 'Gsat_iqr', 'Ksat_min'
    ]
    
    # Create output directory
    os.makedirs('saved_models', exist_ok=True)
    
    # Load data
    print("Loading data...")
    prod_logs = pd.read_csv('Well_log_data_production_wells.csv')
    prod_hist = pd.read_csv('Production_history_production_wells.csv')
    
    # Create features
    print("Creating well-level features...")
    X_prod = create_well_features_df(prod_logs)
    y_df = get_target(prod_hist)
    
    # Merge
    data = X_prod.merge(y_df, on='Well_ID', how='inner')
    
    target = 'y_3yr_cum_oil'
    groups = data['Well_ID'].values
    
    # Select only best features (handle missing ones gracefully)
    available_features = [f for f in BEST_FEATURES if f in data.columns]
    print(f"Using {len(available_features)} of {len(BEST_FEATURES)} best features")
    
    X = data[available_features].copy()
    y = data[target].values
    
    # Cross-validate first to confirm performance
    print("\nValidating model performance with GroupKFold...")
    gkf = GroupKFold(n_splits=5)
    
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', ExtraTreesRegressor(
            n_estimators=800,
            min_samples_leaf=1,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
    
    pred = cross_val_predict(model, X, y, cv=gkf, groups=groups, n_jobs=-1)
    rmse_val = rmse(y, pred)
    r2_val = r2_score(y, pred)
    
    print(f"  RMSE: {rmse_val/1e6:.3f}M BBL")
    print(f"  R²:   {r2_val:.4f}")
    
    # Train final model on all data
    print("\nTraining final model on all data...")
    final_model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', ExtraTreesRegressor(
            n_estimators=800,
            min_samples_leaf=1,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
    final_model.fit(X, y)
    
    # Save model
    model_path = 'saved_models/extratrees_best_40features.joblib'
    print(f"\nSaving model to {model_path}...")
    joblib.dump(final_model, model_path)
    
    # Save metadata
    metadata = {
        'model_type': 'ExtraTreesRegressor',
        'n_features': len(available_features),
        'features': available_features,
        'hyperparameters': {
            'n_estimators': 800,
            'min_samples_leaf': 1,
            'max_features': 0.8,
            'random_state': RANDOM_STATE
        },
        'cv_metrics': {
            'rmse_bbl': rmse_val,
            'rmse_millions': rmse_val / 1e6,
            'r2': r2_val
        },
        'training_samples': len(y),
        'target_stats': {
            'mean': float(y.mean()),
            'std': float(y.std()),
            'min': float(y.min()),
            'max': float(y.max())
        }
    }
    
    metadata_path = 'saved_models/extratrees_best_40features_metadata.json'
    print(f"Saving metadata to {metadata_path}...")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Save feature list separately for easy reference
    features_path = 'saved_models/best_40_features.txt'
    with open(features_path, 'w') as f:
        for feat in available_features:
            f.write(f"{feat}\n")
    
    print(f"\n{'='*60}")
    print("MODEL SAVED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"  Model:    {model_path}")
    print(f"  Metadata: {metadata_path}")
    print(f"  Features: {features_path}")
    print(f"\n  RMSE:     {rmse_val/1e6:.3f}M BBL")
    print(f"  R²:       {r2_val:.4f}")
    print(f"{'='*60}")
