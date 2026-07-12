import pandas as pd
import numpy as np

def aggregate_logs(df_logs):
    """
    Aggregates well logs to well-level features.
    Computes mean, median, std, min, max for each numerical log column.
    """
    # Group by Well_ID
    # Exclude X, Y, Z from aggregation statistics if they are constant per well, 
    # but we might want them. 
    # Actually, X and Y should be constant per well. Z varies.
    # We'll take the mean of X and Y just to get the location.
    
    # Columns to aggregate
    cols_to_agg = [c for c in df_logs.columns if c not in ['Well_ID', 'X', 'Y']]
    
    agg_funcs = ['mean', 'median', 'std', 'min', 'max']
    
    df_agg = df_logs.groupby('Well_ID')[cols_to_agg].agg(agg_funcs)
    
    # Flatten multi-level columns
    df_agg.columns = ['_'.join(col).strip() for col in df_agg.columns.values]
    
    # Add back X and Y (taking the first value as they should be constant)
    df_loc = df_logs.groupby('Well_ID')[['X', 'Y']].first()
    
    df_final = pd.merge(df_loc, df_agg, left_index=True, right_index=True)
    
    return df_final

def extract_map_features(df_features, sand_map):
    """
    Extracts sand proportion at the well location.
    Assumes X, Y are 0-based indices matching the map dimensions.
    """
    # Convert X, Y to integers
    coords = df_features[['X', 'Y']].round().astype(int)
    
    # Handle bounds (clip to map size)
    max_y, max_x = sand_map.shape
    coords['X'] = coords['X'].clip(0, max_x - 1)
    coords['Y'] = coords['Y'].clip(0, max_y - 1)
    
    # Extract values. Note: numpy implies [row, col] -> [Y, X] usually
    # If standard Cartesian, Map[Y, X]
    
    sand_vals = []
    for idx, row in coords.iterrows():
        val = sand_map[row['Y'], row['X']]
        sand_vals.append(val)
        
    df_features['Sand_Prop'] = sand_vals
    return df_features

def calculate_targets(df_history):
    """
    Calculates cumulative 3-year (36 months) oil production for each well.
    Assumes df_history has 'Well_ID', 'Date', 'Cumulative Oil Production'.
    """
    # Sort by Well_ID and Date
    df_sorted = df_history.sort_values(by=['Well_ID', 'Date'])
    
    target_data = []
    
    for well_id, group in df_sorted.groupby('Well_ID'):
        # Reset index to get month numbers 0, 1, 2...
        group = group.reset_index(drop=True)
        
        # We need the value at Month 36 (index 35) or the last available if < 36?
        # Requirement: "Predict Cumulative three years oil production"
        # If a well has < 36 months, we might need to extrapolate or drop it?
        # But training wells (1-71) should have sufficient history.
        
        if len(group) >= 36:
            # Find duplicate or similar column names
            oil_col = [c for c in group.columns if "Oil" in c and "Cumulative" in c]
            if not oil_col:
                raise KeyError(f"Could not find Cumulative Oil column in {group.columns.tolist()}")
            oil_col = oil_col[0]
            
            # Get the cumulative production at month 36 (i.e., the 36th record)
            # Warning: "Cumulative" column might be cumulative from start.
            # If the first record is Month 1.
            cum_prod_36 = group.iloc[35][oil_col]
            target_data.append({'Well_ID': well_id, 'Target_3Year_Oil': cum_prod_36})
        else:
            # If well has less than 36 months, take the max (and maybe note it)
            # For now, let's stick to 36.
            print(f"Warning: Well {well_id} has only {len(group)} months of data.")
            pass
            
    return pd.DataFrame(target_data)
