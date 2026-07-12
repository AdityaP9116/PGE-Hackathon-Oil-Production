
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

def facies_entropy(proportions: np.ndarray) -> float:
    """Calculate entropy of facies distribution."""
    p = proportions[proportions > 0]
    return float(-(p * np.log(p)).sum())

def to_index(val, vmin, vmax, n):
    """Robust coordinate to index mapping with scaling."""
    # This is the "secret sauce" from jarvis_v3 - independent of raw coordinate range
    if vmin >= 0 and vmax <= (n-1):
        return int(np.clip(int(np.round(val)), 0, n-1))
    if vmax == vmin:
        return 0
    # Scale strictly to 0..n-1 range
    scaled = (val - vmin) / (vmax - vmin) * (n - 1)
    return int(np.clip(int(np.round(scaled)), 0, n-1))

def add_sand_features(df: pd.DataFrame, sand_map: np.ndarray, x_min, x_max, y_min, y_max) -> pd.DataFrame:
    """Add sand map value and neighborhood mean using ROBUST scaling."""
    df = df.copy()
    ny, nx = sand_map.shape
    
    vals, means = [], []
    for _, row in df.iterrows():
        x, y = row.get("X", -1), row.get("Y", -1)
        
        if pd.isna(x) or pd.isna(y):
            vals.append(np.nan)
            means.append(np.nan)
            continue
            
        # Robust scaling logic
        xi = to_index(x, x_min, x_max, nx)
        yi = to_index(y, y_min, y_max, ny)
        
        # Direct value
        vals.append(float(sand_map[yi, xi]))
        
        # 3x3 Neighborhood mean
        y0, y1 = max(0, yi-1), min(ny, yi+2)
        x0, x1 = max(0, xi-1), min(nx, xi+2)
        patch = sand_map[y0:y1, x0:x1]
        means.append(float(patch.mean()))
        
    df["sand_prop"] = vals
    df["sand_prop_local_mean"] = means
    return df

def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add high-signal rock-physics ratios / attributes."""
    out = df.copy()
    eps = 1e-9

    # Vp/Vs Ratio
    if {"Vp", "Vs"}.issubset(out.columns):
        out["Vp_Vs"] = out["Vp"] / (out["Vs"] + eps)

        # Poisson's ratio
        r = out["Vp_Vs"]
        r2 = r * r
        denom = (r2 - 1.0)
        # 0.5 * (R^2 - 2) / (R^2 - 1)
        out["poisson"] = np.where(np.abs(denom) > 1e-6, 0.5 * (r2 - 2.0) / denom, np.nan)

    # Elastic Impedance Ratios
    if {"AI", "SI"}.issubset(out.columns):
        out["AI_SI"] = out["AI"] / (out["SI"] + eps)

    # Lambda-Rho / Mu-Rho (using bulk density as rho proxy)
    if {"Vp", "Vs", "rho_b"}.issubset(out.columns):
        rho = out["rho_b"].astype(float)
        vp = out["Vp"].astype(float)
        vs = out["Vs"].astype(float)
        out["mu_rho"] = (vs**2) * rho
        out["lambda_rho"] = (vp**2 - 2*(vs**2)) * rho

    # Brittleness proxy (Example: higher Vs + lower poisson)
    if {"Vs", "poisson"}.issubset(out.columns):
        out["brittle_proxy"] = out["Vs"] / (out["poisson"].clip(lower=0.05, upper=0.45) + eps)

    return out

def aggregate_well_features(log_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate depth-level logs to well-level features."""
    
    # 1. Add physics features at depth level first
    log_df = add_physics_features(log_df)
    
    id_cols = {"Well_ID", "X", "Y", "Depth_m"}
    num_cols = [c for c in log_df.columns if c not in id_cols and pd.api.types.is_numeric_dtype(log_df[c])]
    has_facies = "facies" in log_df.columns
    
    feats = []
    
    for wid, g in log_df.groupby("Well_ID"):
        row = {"Well_ID": wid}
        
        # Coords (constant per well)
        row["X"] = float(g["X"].iloc[0]) if "X" in g.columns else np.nan
        row["Y"] = float(g["Y"].iloc[0]) if "Y" in g.columns else np.nan
        
        # Facies stats
        if has_facies:
            fac = g["facies"].dropna().astype(int)
            if len(fac) > 0:
                vals = fac.value_counts(normalize=True).sort_index()
                # Entropy
                row["facies_entropy"] = facies_entropy(vals.values)
                # Mode
                row["facies_mode"] = int(fac.mode().iloc[0])
            else:
                row["facies_entropy"] = np.nan
                row["facies_mode"] = np.nan
        
        # Numeric Stats
        for c in num_cols:
            s = g[c].astype(float)
            row[f"{c}_mean"] = float(s.mean())
            row[f"{c}_std"] = float(s.std())
            row[f"{c}_min"] = float(s.min())
            row[f"{c}_max"] = float(s.max())
            row[f"{c}_p10"] = float(np.nanpercentile(s, 10))
            row[f"{c}_p90"] = float(np.nanpercentile(s, 90))
            
        feats.append(row)
        
    return pd.DataFrame(feats)

def add_spatial_knn_features(X_prod: pd.DataFrame, X_pre: pd.DataFrame, k_neighbors_list: list = None) -> tuple:
    """Add multi-scale spatial neighborhood features (mean/std of neighbors at different scales).
    
    Args:
        X_prod: Production well features
        X_pre: Pre-production well features
        k_neighbors_list: List of k values for multi-scale features [5, 10, 20, 50]
    """
    if k_neighbors_list is None:
        k_neighbors_list = [5, 10, 20, 50]  # Multi-scale default
    
    # Concatenate to find neighbors across ALL wells
    all_df = pd.concat([X_prod.copy(), X_pre.copy()], ignore_index=True)
    
    coords = all_df[["X", "Y"]].astype(float).values.copy()
    col_means = np.nanmean(coords, axis=0)
    inds_nan = np.isnan(coords)
    coords[inds_nan] = np.take(col_means, np.where(inds_nan)[1])
    
    # Features to aggregate from neighbors (high signal ones)
    preferred_cols = [
        "sand_prop", "sand_prop_local_mean", 
        "Vp_mean", "Vs_mean", "AI_mean", "rho_b_mean", 
        "poisson_mean", "brittle_proxy_mean"
    ]
    base_cols = [c for c in preferred_cols if c in all_df.columns]
    
    # Process each scale
    max_k = max(k_neighbors_list)
    nn = NearestNeighbors(n_neighbors=min(max_k + 1, len(all_df)), metric="euclidean")
    nn.fit(coords)
    dists, idxs = nn.kneighbors(coords)
    
    # Exclude self (first column)
    all_neigh_idxs = idxs[:, 1:]  # Shape: (N, max_k)
    all_neigh_dists = dists[:, 1:]  # Shape: (N, max_k)
    
    for k in k_neighbors_list:
        # Use first k neighbors
        neigh_idxs = all_neigh_idxs[:, :k]
        neigh_dists = all_neigh_dists[:, :k]
        
        # Distance features
        all_df[f"knn{k}_dist_mean"] = neigh_dists.mean(axis=1)
        all_df[f"knn{k}_dist_std"] = neigh_dists.std(axis=1)
        
        # Neighbor value aggregation
        for c in base_cols:
            vals = all_df[c].astype(float).values
            neigh_vals = vals[neigh_idxs]  # (N, k)
            all_df[f"knn{k}_{c}_mean"] = np.nanmean(neigh_vals, axis=1)
            all_df[f"knn{k}_{c}_std"] = np.nanstd(neigh_vals, axis=1)
        
    # Split back
    X_prod_out = all_df.iloc[:len(X_prod)].reset_index(drop=True)
    X_pre_out = all_df.iloc[len(X_prod):].reset_index(drop=True)
    
    return X_prod_out, X_pre_out

