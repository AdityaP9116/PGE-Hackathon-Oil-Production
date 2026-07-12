"""
Feature Selection Grid Search for ExtraTrees
=============================================
Tests different numbers of top features (based on importance) to find optimal subset.

Approach:
1. Train ExtraTrees on all features to get feature importances
2. Select top-k features for different values of k
3. Evaluate each subset with GroupKFold CV
4. Report best performing configuration
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import time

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
            vals = fac.value_counts(normalize=True).sort_index()
            for k, v in vals.items():
                row[f'facies_prop_{k}'] = float(v)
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
        
        mean_val = row[f'{c}_mean']
        if abs(mean_val) > 1e-9:
            row[f'{c}_cv'] = float(row[f'{c}_std'] / abs(mean_val))
        else:
            row[f'{c}_cv'] = 0.0
        
        row[f'{c}_range'] = row[f'{c}_max'] - row[f'{c}_min']
        row[f'{c}_iqr'] = float(np.percentile(valid, 75) - np.percentile(valid, 25))
    
    # Physics-based interaction features
    if 'phi_mean' in row and 'perm_mean' in row:
        row['phi_x_perm_mean'] = row['phi_mean'] * row['perm_mean']
    if 'phi_mean' in row and 'gross_thickness' in row:
        row['phi_x_thickness'] = row['phi_mean'] * row['gross_thickness']
    if 'perm_mean' in row and 'gross_thickness' in row:
        row['perm_x_thickness'] = row['perm_mean'] * row['gross_thickness']
    
    # Net pay features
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
    feature_cols = [c for c in data.columns if c not in ['Well_ID', target]]
    X = data[feature_cols].copy()
    y = data[target].values
    
    print(f"Total features: {len(feature_cols)}")
    print(f"Samples: {len(y)}")
    
    # Setup
    gkf = GroupKFold(n_splits=5)
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    # STEP 1: Train on all features to get importances
    print("\n" + "="*70)
    print("STEP 1: Training ExtraTrees on all features to get importances...")
    print("="*70)
    
    et_full = ExtraTreesRegressor(
        n_estimators=800,
        min_samples_leaf=1,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    et_full.fit(X_imputed, y)
    
    # Get and sort importances
    importances = pd.DataFrame({
        'feature': feature_cols,
        'importance': et_full.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 20 most important features:")
    print(importances.head(20).to_string(index=False))
    
    # STEP 2: Test different numbers of features
    print("\n" + "="*70)
    print("STEP 2: Testing different feature counts...")
    print("="*70)
    
    # Feature counts to test
    n_features_list = [10, 20, 30, 40, 50, 60, 80, 100, 120, 150, len(feature_cols)]
    n_features_list = [n for n in n_features_list if n <= len(feature_cols)]
    
    results = []
    
    for n_features in n_features_list:
        start_time = time.time()
        
        # Select top features
        top_features = importances.head(n_features)['feature'].tolist()
        X_subset = X[top_features].copy()
        X_subset_imputed = imputer.fit_transform(X_subset)
        
        # Create pipeline
        model = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', ExtraTreesRegressor(
                n_estimators=800,
                min_samples_leaf=1,
                max_features=min(0.8, 1.0),  # Can't be > 1.0 for small feature sets
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])
        
        # Cross-validate
        pred = cross_val_predict(model, X_subset, y, cv=gkf, groups=groups, n_jobs=-1)
        
        rmse_val = rmse(y, pred)
        r2_val = r2_score(y, pred)
        elapsed = time.time() - start_time
        
        results.append({
            'n_features': n_features,
            'rmse': rmse_val,
            'r2': r2_val,
            'time': elapsed
        })
        
        print(f"  n_features={n_features:>3}: RMSE={rmse_val/1e6:.3f}M BBL, R²={r2_val:.4f} ({elapsed:.1f}s)")
    
    # STEP 3: Summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    results_df = pd.DataFrame(results)
    best_idx = results_df['rmse'].idxmin()
    best = results_df.loc[best_idx]
    
    print(f"\n{'n_features':<12} {'RMSE (M BBL)':<15} {'R²':<10} {'Time (s)':<10}")
    print("-"*50)
    for _, row in results_df.iterrows():
        marker = " ***BEST***" if row['n_features'] == best['n_features'] else ""
        print(f"{int(row['n_features']):<12} {row['rmse']/1e6:<15.3f} {row['r2']:<10.4f} {row['time']:<10.1f}{marker}")
    
    print(f"\n{'='*70}")
    print(f"BEST CONFIGURATION:")
    print(f"  - Number of features: {int(best['n_features'])}")
    print(f"  - RMSE: {best['rmse']/1e6:.3f}M BBL")
    print(f"  - R²: {best['r2']:.4f}")
    print(f"{'='*70}")
    
    # Save top features
    top_n = int(best['n_features'])
    best_features = importances.head(top_n)['feature'].tolist()
    print(f"\nTop {top_n} features saved to 'best_features.txt'")
    with open('best_features.txt', 'w') as f:
        for feat in best_features:
            f.write(f"{feat}\n")
