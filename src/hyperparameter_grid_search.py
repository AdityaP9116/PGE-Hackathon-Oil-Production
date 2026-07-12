"""
In-Depth Hyperparameter Grid Search for ExtraTrees
===================================================
Comprehensive grid search over key ExtraTrees hyperparameters
using the optimal 40-feature set.

Tests:
- n_estimators: [500, 800, 1200, 1500]
- min_samples_leaf: [1, 2, 3, 4, 5]
- min_samples_split: [2, 5, 10]
- max_features: [0.5, 0.6, 0.7, 0.8, 0.9, 'sqrt']
- max_depth: [None, 15, 20, 25, 30]
- bootstrap: [True, False]
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from itertools import product
import time
import json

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
    features = []
    for well_id, group in logs_df.groupby('Well_ID'):
        row = {'Well_ID': well_id}
        row.update(well_features(group))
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


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


if __name__ == "__main__":
    # Best 40 features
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
    
    print("Loading data...")
    prod_logs = pd.read_csv('Well_log_data_production_wells.csv')
    prod_hist = pd.read_csv('Production_history_production_wells.csv')
    
    print("Creating features...")
    X_prod = create_well_features_df(prod_logs)
    y_df = get_target(prod_hist)
    data = X_prod.merge(y_df, on='Well_ID', how='inner')
    
    target = 'y_3yr_cum_oil'
    groups = data['Well_ID'].values
    available_features = [f for f in BEST_FEATURES if f in data.columns]
    X = data[available_features].copy()
    y = data[target].values
    
    print(f"Features: {len(available_features)}, Samples: {len(y)}")
    
    # Impute once for all tests
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    gkf = GroupKFold(n_splits=5)
    
    # =====================================================================
    # HYPERPARAMETER GRID
    # =====================================================================
    param_grid = {
        'n_estimators': [500, 800, 1200],
        'min_samples_leaf': [1, 2, 3, 4],
        'min_samples_split': [2, 5, 10],
        'max_features': [0.6, 0.7, 0.8, 0.9],
        'max_depth': [None, 20, 25],
        'bootstrap': [False]  # ExtraTrees typically better without bootstrap
    }
    
    # Calculate total combinations
    total = 1
    for v in param_grid.values():
        total *= len(v)
    
    print(f"\n{'='*70}")
    print(f"HYPERPARAMETER GRID SEARCH")
    print(f"{'='*70}")
    print(f"Total configurations to test: {total}")
    print(f"Parameters:")
    for k, v in param_grid.items():
        print(f"  {k}: {v}")
    print(f"{'='*70}\n")
    
    # Generate all combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(product(*values))
    
    results = []
    best_rmse = float('inf')
    best_config = None
    
    start_total = time.time()
    
    for i, combo in enumerate(combinations):
        params = dict(zip(keys, combo))
        
        start = time.time()
        
        model = ExtraTreesRegressor(
            n_estimators=params['n_estimators'],
            min_samples_leaf=params['min_samples_leaf'],
            min_samples_split=params['min_samples_split'],
            max_features=params['max_features'],
            max_depth=params['max_depth'],
            bootstrap=params['bootstrap'],
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        
        pred = cross_val_predict(model, X_imputed, y, cv=gkf, groups=groups, n_jobs=1)
        
        rmse_val = rmse(y, pred)
        r2_val = r2_score(y, pred)
        elapsed = time.time() - start
        
        results.append({
            **params,
            'rmse': rmse_val,
            'r2': r2_val,
            'time': elapsed
        })
        
        # Track best
        if rmse_val < best_rmse:
            best_rmse = rmse_val
            best_config = params.copy()
            best_r2 = r2_val
            marker = " *** NEW BEST ***"
        else:
            marker = ""
        
        # Progress update every 10 configs
        if (i + 1) % 10 == 0 or i == 0:
            elapsed_total = time.time() - start_total
            remaining = (elapsed_total / (i + 1)) * (total - i - 1)
            print(f"[{i+1}/{total}] RMSE={rmse_val/1e6:.3f}M, R²={r2_val:.4f} | "
                  f"Best={best_rmse/1e6:.3f}M | ETA: {remaining/60:.1f}min{marker}")
    
    total_time = time.time() - start_total
    
    # =====================================================================
    # RESULTS
    # =====================================================================
    print(f"\n{'='*70}")
    print("GRID SEARCH COMPLETE!")
    print(f"{'='*70}")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Configurations tested: {total}")
    
    # Sort by RMSE
    results_df = pd.DataFrame(results).sort_values('rmse')
    
    print(f"\n{'='*70}")
    print("TOP 10 CONFIGURATIONS")
    print(f"{'='*70}")
    
    top10 = results_df.head(10)
    for idx, row in top10.iterrows():
        print(f"\nRMSE: {row['rmse']/1e6:.3f}M BBL, R²: {row['r2']:.4f}")
        print(f"  n_estimators={row['n_estimators']}, min_samples_leaf={row['min_samples_leaf']}, "
              f"min_samples_split={row['min_samples_split']}")
        print(f"  max_features={row['max_features']}, max_depth={row['max_depth']}, "
              f"bootstrap={row['bootstrap']}")
    
    print(f"\n{'='*70}")
    print("BEST CONFIGURATION")
    print(f"{'='*70}")
    print(f"RMSE: {best_rmse/1e6:.3f}M BBL")
    print(f"R²:   {best_r2:.4f}")
    print(f"\nHyperparameters:")
    for k, v in best_config.items():
        print(f"  {k}: {v}")
    
    # Compare to baseline
    baseline_rmse = 2.603e6
    improvement = (baseline_rmse - best_rmse) / baseline_rmse * 100
    print(f"\n{'='*70}")
    print(f"IMPROVEMENT vs BASELINE (n_est=800, leaf=1, feat=0.8)")
    print(f"{'='*70}")
    print(f"Baseline RMSE:  {baseline_rmse/1e6:.3f}M BBL")
    print(f"Best RMSE:      {best_rmse/1e6:.3f}M BBL")
    print(f"Improvement:    {improvement:.2f}%")
    print(f"{'='*70}")
    
    # Save results
    results_df.to_csv('hyperparameter_grid_results.csv', index=False)
    print(f"\nFull results saved to 'hyperparameter_grid_results.csv'")
    
    # Save best config
    best_result = {
        'best_config': best_config,
        'best_rmse': best_rmse,
        'best_rmse_millions': best_rmse / 1e6,
        'best_r2': best_r2,
        'improvement_percent': improvement,
        'total_configs_tested': total
    }
    with open('best_hyperparameters.json', 'w') as f:
        json.dump(best_result, f, indent=2)
    print(f"Best config saved to 'best_hyperparameters.json'")
