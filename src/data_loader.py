import pandas as pd
import numpy as np
import os

def load_data(base_dir):
    """
    Loads all data files from the base directory.
    Returns:
        df_prod_logs, df_preprod_logs, df_history, sand_map
    """
    well_log_prod_path = os.path.join(base_dir, "Well_log_data_production_wells.csv")
    well_log_preprod_path = os.path.join(base_dir, "Well_log_data_preproduction_wells.csv")
    prod_history_path = os.path.join(base_dir, "Production_history_production_wells.csv")
    sand_map_path = os.path.join(base_dir, "2d_sand_proportion.npy")
    
    df_prod_logs = pd.read_csv(well_log_prod_path)
    df_preprod_logs = pd.read_csv(well_log_preprod_path)
    df_history = pd.read_csv(prod_history_path)
    sand_map = np.load(sand_map_path)
    
    return df_prod_logs, df_preprod_logs, df_history, sand_map

def clean_well_logs(df):
    """
    Replaces placeholder values (-999, -9999) with NaN.
    """
    df_clean = df.replace([-999, -9999, -999.0, -9999.0], np.nan)
    
    # Impute missing values with median
    # We should impute per well if possible? Or global median? 
    # Global median per column is safer for now.
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    
    # Identify numeric columns (exclude Well_ID if present, though median of Well_ID is harmless but useless)
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    
    df_clean[numeric_cols] = imputer.fit_transform(df_clean[numeric_cols])
    
    return df_clean
