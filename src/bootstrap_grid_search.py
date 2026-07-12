"""
Bootstrap Uncertainty Grid Search
=================================
Optimizes the method for generating P10/P50/P90 confidence intervals.

Goal:
1. Maximize calibration (when we say 80% confidence, we capture ~80% of truth).
2. Minimize interval width (tighter bounds = more useful predictions).

Metric: Check Score (Pinball Loss) + Calibration Error
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
import json
import time

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def pinball_loss(y_true, y_pred, quantiles):
    """Calculate Pinball Loss (Check Score) for multiple quantiles."""
    loss = 0.0
    for q in quantiles:
        # y_pred is a dict with keys 'q10', 'q50', 'q90' etc.
        q_key = f'q{int(q*100)}'
        if q_key in y_pred:
            err = y_true - y_pred[q_key]
            loss += np.mean(np.maximum(q * err, (q - 1) * err))
    return loss

def get_interval_metrics(y_true, lower, upper):
    """Calculate coverage and width metrics."""
    # Coverage: Fraction of true values inside the interval
    coverage = np.mean((y_true >= lower) & (y_true <= upper))
    
    # Width: Average width of the interval
    width = np.mean(upper - lower)
    
    return coverage, width

def run_bootstrap_prediction(model, X_train, y_train, X_val, n_bootstraps=100, 
                           subsample_ratio=1.0, residual_mode='constant'):
    """
    Generate P10/P50/P90 predictions using bootstrap.
    """
    n_train = X_train.shape[0]
    n_subsample = int(n_train * subsample_ratio)
    
    # Store predictions from each bootstrap model
    bootstrap_preds = []
    
    # Train bootstrap predictions
    for b in range(n_bootstraps):
        # Bootstrap sample
        indices = np.random.choice(n_train, n_subsample, replace=True)
        X_boot = X_train.iloc[indices]
        y_boot = y_train[indices]
        
        # Fit clone of model
        boot_model = clone(model)
        boot_model.fit(X_boot, y_boot)
        
        # Predict
        preds = boot_model.predict(X_val)
        bootstrap_preds.append(preds)
    
    bootstrap_preds = np.array(bootstrap_preds)
    
    # Calculate Base Quantiles (P10, P50, P90)
    q10 = np.percentile(bootstrap_preds, 10, axis=0)
    q50 = np.percentile(bootstrap_preds, 50, axis=0)
    q90 = np.percentile(bootstrap_preds, 90, axis=0)
    
    # Residual Correction (Aleatoric Uncertainty)
    # -------------------------------------------
    train_preds = model.predict(X_train)
    residuals = y_train - train_preds
    
    if residual_mode == 'constant':
        # Add constant noise distribution to the quantiles
        res_q10 = np.percentile(residuals, 10)
        res_q90 = np.percentile(residuals, 90)
        
        final_q10 = q10 + res_q10
        final_q90 = q90 + res_q90
        
    elif residual_mode == 'heteroscedastic':
        # Residuals scale with predicted value size (common in oil production)
        # Model: |residual| = alpha * y_pred
        abs_res = np.abs(residuals)
        # Simple scaling factor (avoid division by zero)
        scale_factor = np.mean(abs_res / (train_preds + 1.0))
        
        # Add scaled noise: width depends on prediction magnitude
        noise_width = q50 * scale_factor * 1.645  # Approx scaling for 90% interval
        final_q10 = q10 - (noise_width * 0.5)
        final_q90 = q90 + (noise_width * 0.5)
        
    else: # 'raw_bootstrap' - no residual correction
        final_q10 = q10
        final_q90 = q90
        
    return {
        'q10': final_q10,
        'q50': q50,
        'q90': final_q90
    }

# --- Feature extraction logic handles (copied from previous) ---
def facies_entropy(proportions: np.ndarray) -> float:
    p = proportions[proportions > 0]
    if len(p) == 0: return 0.0
    return float(-(p * np.log(p)).sum())

def well_features(well_df: pd.DataFrame) -> dict:
    row = {}
    id_cols = {'Well_ID', 'X', 'Y', 'Z'}
    num_cols = [c for c in well_df.columns if c not in id_cols and pd.api.types.is_numeric_dtype(well_df[c])]
    if 'X' in well_df.columns: row['X'] = float(well_df['X'].iloc[0])
    if 'Y' in well_df.columns: row['Y'] = float(well_df['Y'].iloc[0])
    if 'Z' in well_df.columns:
        row['Z_min'] = float(well_df['Z'].min())
        row['Z_max'] = float(well_df['Z'].max())
        row['gross_thickness'] = float(well_df['Z'].max() - well_df['Z'].min() + 1.0)
    if 'facies' in well_df.columns:
        fac = well_df['facies'].dropna().astype(int)
        if len(fac) > 0:
            vals = fac.value_counts(normalize=True).sort_index()
            for k, v in vals.items(): row[f'facies_prop_{k}'] = float(v)
            row['facies_mode'] = int(fac.mode().iloc[0])
            row['facies_entropy'] = facies_entropy(vals.values)
            row['dominant_facies_prop'] = float(vals.max())
            row['n_facies_types'] = len(vals)
    for c in num_cols:
        s = well_df[c].astype(float)
        valid = s.dropna()
        if len(valid) == 0: continue
        row[f'{c}_mean'] = float(valid.mean())
        row[f'{c}_std'] = float(valid.std())
        row[f'{c}_min'] = float(valid.min())
        row[f'{c}_max'] = float(valid.max())
        row[f'{c}_p10'] = float(np.percentile(valid, 10))
        row[f'{c}_p50'] = float(np.percentile(valid, 50))
        row[f'{c}_p90'] = float(np.percentile(valid, 90))
        mean_val = row[f'{c}_mean']
        if abs(mean_val) > 1e-9: row[f'{c}_cv'] = float(row[f'{c}_std'] / abs(mean_val))
        else: row[f'{c}_cv'] = 0.0
        row[f'{c}_range'] = row[f'{c}_max'] - row[f'{c}_min']
        row[f'{c}_iqr'] = float(np.percentile(valid, 75) - np.percentile(valid, 25))
    if 'phi_mean' in row and 'perm_mean' in row: row['phi_x_perm_mean'] = row['phi_mean'] * row['perm_mean']
    if 'phi_mean' in row and 'gross_thickness' in row: row['phi_x_thickness'] = row['phi_mean'] * row['gross_thickness']
    if 'perm_mean' in row and 'gross_thickness' in row: row['perm_x_thickness'] = row['perm_mean'] * row['gross_thickness']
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
        if len(d) == 0: return 0.0
        return float(d.iloc[-1][oil_col])
    ys = []
    for wid, g in prod_hist_df.sort_values('Date').groupby('Well_ID'):
        start_cum = cum_at_or_before(g, START)
        end_cum = cum_at_or_before(g, END)
        ys.append({'Well_ID': wid, 'y_3yr_cum_oil': max(0.0, end_cum - start_cum)})
    return pd.DataFrame(ys)

if __name__ == "__main__":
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
    
    BEST_PARAMS = {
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
    
    print("Creating features...")
    X_prod = create_well_features_df(prod_logs)
    y_df = get_target(prod_hist)
    data = X_prod.merge(y_df, on='Well_ID', how='inner')
    
    target = 'y_3yr_cum_oil'
    available_features = [f for f in BEST_FEATURES if f in data.columns]
    X = data[available_features].copy()
    y = data[target].values
    groups = data['Well_ID'].values
    
    # Pre-impute
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    # GRID SEARCH PARAMETERS
    grid = [
        {'n_bootstraps': 50, 'subsample': 0.8, 'residual': 'raw_bootstrap'},
        {'n_bootstraps': 100, 'subsample': 0.8, 'residual': 'raw_bootstrap'},
        
        {'n_bootstraps': 50, 'subsample': 0.8, 'residual': 'constant'},
        {'n_bootstraps': 100, 'subsample': 0.8, 'residual': 'constant'},
        
        {'n_bootstraps': 50, 'subsample': 0.8, 'residual': 'heteroscedastic'},
        {'n_bootstraps': 100, 'subsample': 0.8, 'residual': 'heteroscedastic'},
        # Additional heteroscedastic variations
        {'n_bootstraps': 100, 'subsample': 0.9, 'residual': 'heteroscedastic'},
        {'n_bootstraps': 100, 'subsample': 1.0, 'residual': 'heteroscedastic'},
    ]
    
    print(f"\n{'='*80}")
    print(f"BOOTSTRAP CALIBRATION GRID SEARCH")
    print(f"Target: achieve ~80% coverage for P10-P90 interval with minimal width")
    print(f"{'='*80}")
    
    gkf = GroupKFold(n_splits=5)
    
    results = []
    
    for cfg in grid:
        print(f"\nTesting: {cfg}...")
        
        fold_coverages = []
        fold_widths = []
        fold_losses = []
        
        start = time.time()
        
        for train_idx, val_idx in gkf.split(X_imputed, y, groups):
            X_tr, y_tr = X_imputed.iloc[train_idx], y[train_idx]
            X_val, y_val = X_imputed.iloc[val_idx], y[val_idx]
            
            # Base model fitting
            base_model = ExtraTreesRegressor(**BEST_PARAMS)
            base_model.fit(X_tr, y_tr)
            
            # Run bootstrap prediction
            preds = run_bootstrap_prediction(
                base_model, X_tr, y_tr, X_val, 
                n_bootstraps=cfg['n_bootstraps'],
                subsample_ratio=cfg['subsample'],
                residual_mode=cfg['residual']
            )
            
            # Evaluate using P10 and P90
            cov, wid = get_interval_metrics(y_val, preds['q10'], preds['q90'])
            loss = pinball_loss(y_val, preds, [0.1, 0.5, 0.9])
            
            fold_coverages.append(cov)
            fold_widths.append(wid)
            fold_losses.append(loss)
        
        avg_cov = np.mean(fold_coverages)
        avg_wid = np.mean(fold_widths)
        avg_loss = np.mean(fold_losses)
        
        # Calibration Error: how far away from 80% coverage are we?
        calib_error = abs(avg_cov - 0.80)
        
        results.append({
            **cfg,
            'coverage': avg_cov,
            'width_millions': avg_wid / 1e6,
            'pinball_loss': avg_loss,
            'calib_error': calib_error,
            'time': time.time() - start
        })
        
        print(f"  Coverage: {avg_cov*100:.1f}% (Target 80%) | Width: {avg_wid/1e6:.2f}M | Cost: {avg_loss:.2f}")

    # RESULTS SUMMARY
    print(f"\n{'='*80}")
    print("GRID RESULTS (Ranked by Calibration Error)")
    print(f"{'='*80}")
    
    results_df = pd.DataFrame(results).sort_values('calib_error')
    
    print(f"{'Resid':<14} {'Boot':<4} {'Sub':<4} {'Cov%':<6} {'Width(M)':<8} {'CalibErr':<8}")
    print("-" * 65)
    for _, row in results_df.iterrows():
        marker = " ***BEST***" if row['calib_error'] == results_df.iloc[0]['calib_error'] else ""
        print(f"{row['residual']:<14} {row['n_bootstraps']:<4} {row['subsample']:<4} "
              f"{row['coverage']*100:<6.1f} {row['width_millions']:<8.2f} {row['calib_error']:<8.3f}{marker}")
              
    best = results_df.iloc[0]
    print(f"\nWINNER: {best['residual']} mode with {best['n_bootstraps']} bootstraps")
    
    # Save optimal config
    with open('best_bootstrap_config.json', 'w') as f:
        json.dump(best.to_dict(), f, indent=2)
