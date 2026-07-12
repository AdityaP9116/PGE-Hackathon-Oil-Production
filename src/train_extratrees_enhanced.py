"""
Enhanced ExtraTrees Model with Comprehensive Feature Engineering
================================================================
Based on jarvis_slides_winning.ipynb approach with additional improvements:
- Per-well summary statistics (mean, std, min, max, P10/P50/P90)
- Physics-based features (phi*perm, phi*thickness)
- Facies proportions and entropy
- Coefficient of variation (heterogeneity)
- Spatial features (X, Y coordinates)
- Sand map features (if available)

Target: Improve on the base ExtraTrees RMSE of 2.76M BBL
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict, RandomizedSearchCV
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import sys

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def facies_entropy(proportions: np.ndarray) -> float:
    """Calculate Shannon entropy of facies proportions."""
    p = proportions[proportions > 0]
    if len(p) == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def well_features(well_df: pd.DataFrame) -> dict:
    """
    Extract comprehensive features from a single well's log data.
    
    Features include:
    - Summary statistics (mean, std, min, max, P10/P50/P90) for each numeric column
    - Coefficient of variation (heterogeneity measure)
    - Facies proportions and entropy
    - Physics-based interaction features
    """
    row = {}
    
    # Identify numeric columns (exclude identifiers)
    id_cols = {'Well_ID', 'X', 'Y', 'Z'}
    num_cols = [c for c in well_df.columns if c not in id_cols and pd.api.types.is_numeric_dtype(well_df[c])]
    
    # Spatial coordinates
    if 'X' in well_df.columns:
        row['X'] = float(well_df['X'].iloc[0])
    if 'Y' in well_df.columns:
        row['Y'] = float(well_df['Y'].iloc[0])
    
    # Depth/thickness features
    if 'Z' in well_df.columns:
        row['Z_min'] = float(well_df['Z'].min())
        row['Z_max'] = float(well_df['Z'].max())
        row['gross_thickness'] = float(well_df['Z'].max() - well_df['Z'].min() + 1.0)
    
    # Facies-based features
    if 'facies' in well_df.columns:
        fac = well_df['facies'].dropna().astype(int)
        if len(fac) > 0:
            # Facies proportions
            vals = fac.value_counts(normalize=True).sort_index()
            for k, v in vals.items():
                row[f'facies_prop_{k}'] = float(v)
            
            # Facies mode and entropy
            row['facies_mode'] = int(fac.mode().iloc[0])
            row['facies_entropy'] = facies_entropy(vals.values)
            row['dominant_facies_prop'] = float(vals.max())
            row['n_facies_types'] = len(vals)
    
    # Summary statistics for each numeric column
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
        
        # Coefficient of variation (heterogeneity)
        mean_val = row[f'{c}_mean']
        if abs(mean_val) > 1e-9:
            row[f'{c}_cv'] = float(row[f'{c}_std'] / abs(mean_val))
        else:
            row[f'{c}_cv'] = 0.0
        
        # Range
        row[f'{c}_range'] = row[f'{c}_max'] - row[f'{c}_min']
        
        # IQR (P75 - P25)
        row[f'{c}_iqr'] = float(np.percentile(valid, 75) - np.percentile(valid, 25))
    
    # Physics-based interaction features
    if 'phi_mean' in row and 'perm_mean' in row:
        # Flow capacity (Darcy's law inspired)
        row['phi_x_perm_mean'] = row['phi_mean'] * row['perm_mean']
        
    if 'phi_mean' in row and 'gross_thickness' in row:
        # Pore volume proxy
        row['phi_x_thickness'] = row['phi_mean'] * row['gross_thickness']
        
    if 'perm_mean' in row and 'gross_thickness' in row:
        # Transmissibility proxy
        row['perm_x_thickness'] = row['perm_mean'] * row['gross_thickness']
    
    # Net pay features (if porosity available)
    if 'phi' in num_cols:
        phi_vals = well_df['phi'].dropna().reset_index(drop=True)
        if len(phi_vals) > 0:
            # Count depths with significant porosity
            pay_mask = (phi_vals > 0.05).values  # Threshold for "pay" zone, use .values for numpy array
            row['net_pay_count'] = int(pay_mask.sum())
            row['net_pay_fraction'] = float(pay_mask.sum() / len(phi_vals))
            
            # Average properties in pay zones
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
    """
    Calculate 3-year cumulative oil production increment.
    Dec 1, 2022 -> Nov 1, 2025
    """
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


def evaluate_model(y_true, y_pred, name="model"):
    return {
        'model': name,
        'RMSE': rmse(y_true, y_pred),
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'R2': float(r2_score(y_true, y_pred))
    }


if __name__ == "__main__":
    # Load data
    print("Loading data...")
    prod_logs = pd.read_csv('Well_log_data_production_wells.csv')
    pre_logs = pd.read_csv('Well_log_data_preproduction_wells.csv')
    prod_hist = pd.read_csv('Production_history_production_wells.csv')
    
    print(f"Production wells log data: {prod_logs.shape}")
    print(f"Pre-production wells log data: {pre_logs.shape}")
    print(f"Production history: {prod_hist.shape}")
    
    # Create features
    print("\nCreating well-level features...")
    X_prod = create_well_features_df(prod_logs)
    X_pre = create_well_features_df(pre_logs)
    
    print(f"Production well features: {X_prod.shape}")
    print(f"Pre-production well features: {X_pre.shape}")
    
    # Get target
    print("\nCalculating target variable...")
    y_df = get_target(prod_hist)
    
    # Merge features with target
    data = X_prod.merge(y_df, on='Well_ID', how='inner')
    print(f"Training data: {data.shape}")
    
    # Prepare for modeling
    target = 'y_3yr_cum_oil'
    groups = data['Well_ID'].values
    
    feature_cols = [c for c in data.columns if c not in ['Well_ID', target]]
    X = data[feature_cols].copy()
    y = data[target].values
    
    print(f"\nFeatures: {len(feature_cols)}")
    print(f"Target range: [{y.min()/1e6:.2f}M, {y.max()/1e6:.2f}M] BBL")
    print(f"Target mean: {y.mean()/1e6:.2f}M BBL")
    
    # Setup cross-validation
    gkf = GroupKFold(n_splits=5)
    
    # Preprocessing pipeline (impute + scale for numeric stability)
    preprocessor = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
    ])
    
    # ExtraTrees model
    et_model = Pipeline([
        ('pre', preprocessor),
        ('model', ExtraTreesRegressor(
            n_estimators=800,
            min_samples_leaf=1,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
    
    # Evaluate with cross-validation
    print("\nEvaluating ExtraTrees with GroupKFold CV...")
    et_pred = cross_val_predict(et_model, X, y, cv=gkf, groups=groups, n_jobs=-1)
    et_results = evaluate_model(y, et_pred, "ExtraTrees")
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Model: {et_results['model']}")
    print(f"RMSE:  {et_results['RMSE']/1e6:.2f}M BBL")
    print(f"MAE:   {et_results['MAE']/1e6:.2f}M BBL")
    print(f"R²:    {et_results['R2']:.4f}")
    
    # Also try RandomForest for comparison
    print("\n\nEvaluating RandomForest for comparison...")
    rf_model = Pipeline([
        ('pre', preprocessor),
        ('model', RandomForestRegressor(
            n_estimators=800,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
    rf_pred = cross_val_predict(rf_model, X, y, cv=gkf, groups=groups, n_jobs=-1)
    rf_results = evaluate_model(y, rf_pred, "RandomForest")
    
    print(f"\nModel: {rf_results['model']}")
    print(f"RMSE:  {rf_results['RMSE']/1e6:.2f}M BBL")
    print(f"MAE:   {rf_results['MAE']/1e6:.2f}M BBL")
    print(f"R²:    {rf_results['R2']:.4f}")
    
    # Summary
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'RMSE (M BBL)':<15} {'R²':<10}")
    print(f"{'-'*60}")
    print(f"{et_results['model']:<20} {et_results['RMSE']/1e6:<15.2f} {et_results['R2']:<10.4f}")
    print(f"{rf_results['model']:<20} {rf_results['RMSE']/1e6:<15.2f} {rf_results['R2']:<10.4f}")
    print(f"\nBenchmark: jarvis_slides_winning ExtraTrees = 2.76M RMSE, R² = 0.875")
    print(f"{'='*60}")
