import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def get_map_value(x, y, sand_map):
    """
    Extracts sand proportion from map at (x, y).
    """
    max_y, max_x = sand_map.shape
    x_idx = int(round(x))
    y_idx = int(round(y))
    
    # Clip to bounds
    x_idx = max(0, min(x_idx, max_x - 1))
    y_idx = max(0, min(y_idx, max_y - 1))
    
    return sand_map[y_idx, x_idx]

def create_sequences(df_logs, sand_map, scaler=None, is_train=True):
    """
    Converts DataFrame of logs into 3D numpy array (Wells, Timesteps, Features).
    Also extracts and appends map features to every timestep.
    
    Returns:
        X (np.array): Shape (N_wells, Sequence_Len, N_features)
        well_ids (list): List of well IDs in order
        scaler (object): Fitted scaler
    """
    # Sort by Well_ID and Depth (Z seems to be the depth-like variable, or just original order?)
    # Assuming original order in CSV is correct depth order.
    # The README says "Well_log_data_...csv". 
    # Usually Z is depth. Let's ensure we sort by Z if it varies?
    # Or just trust the grouping. Let's trust groupby preserves order if we don't shuffle.
    
    grouped = df_logs.groupby('Well_ID')
    
    unique_wells = df_logs['Well_ID'].unique()
    
    X_list = []
    well_ids = []
    
    # Feature Selection
    # Dropping Well_ID, X, Y as raw features? 
    # X and Y are useful for the map, but maybe not as raw values if we have the map value.
    # Let's keep Z (depth) as a feature, it's important for positional encoding usually, 
    # but the Transformer learns position from index too. 
    # Let's keep all numerical log columns.
    
    feature_cols = [c for c in df_logs.columns if c not in ['Well_ID', 'X', 'Y']]
    # Note: Z is in feature_cols.
    
    for well_id in unique_wells:
        group = grouped.get_group(well_id)
        
        # Extract Static Features (Map)
        # X and Y should be constant
        x_loc = group['X'].iloc[0]
        y_loc = group['Y'].iloc[0]
        sand_prop = get_map_value(x_loc, y_loc, sand_map)
        
        # Get Log Features
        logs = group[feature_cols].copy()
        
        # Append Map Feature to every timestep
        logs['Sand_Prop'] = sand_prop
        
        # Append to list
        X_list.append(logs.values)
        well_ids.append(well_id)
        
    X_raw = np.array(X_list) # Shape: (N_wells, 21, N_features)
    
    # Scaling
    # We need to scale the features. 
    # Reshape to 2D -> Scale -> Reshape to 3D
    n_wells, n_steps, n_feats = X_raw.shape
    X_flat = X_raw.reshape(-1, n_feats)
    
    if is_train:
        # robust_scaler might be better for logs with spikes, but StandardScaler is standard.
        scaler = StandardScaler()
        X_scaled_flat = scaler.fit_transform(X_flat)
    else:
        if scaler is None:
            raise ValueError("Must provide scaler for inference mode")
        X_scaled_flat = scaler.transform(X_flat)
        
    X_final = X_scaled_flat.reshape(n_wells, n_steps, n_feats)
    
    return X_final, well_ids, scaler
