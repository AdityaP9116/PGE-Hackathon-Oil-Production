"""
Error Analysis - Find Where Model Fails
=======================================
Identifies worst-predicted wells and analyzes their feature patterns.
"""

import numpy as np
import pickle
import os

def analyze_errors(predictions, actuals, X_train, well_names=None):
    """
    Analyze prediction errors to find patterns.
    """
    errors = predictions - actuals
    abs_errors = np.abs(errors)
    
    # Sort by absolute error
    sorted_idx = np.argsort(abs_errors)[::-1]
    
    print("="*60)
    print("ERROR ANALYSIS - Where Model Struggles")
    print("="*60)
    
    print("\n📊 TOP 10 WORST PREDICTIONS:")
    print("-"*60)
    print(f"{'Rank':<6} {'Well':<12} {'Predicted':<12} {'Actual':<12} {'Error':<12}")
    print("-"*60)
    
    for rank, idx in enumerate(sorted_idx[:10], 1):
        well = well_names[idx] if well_names else f"Well_{idx}"
        print(f"{rank:<6} {well:<12} {predictions[idx]:>10.2f}  {actuals[idx]:>10.2f}  {errors[idx]:>+10.2f}")
    
    # Analyze feature patterns
    print("\n📈 FEATURE ANALYSIS OF WORST WELLS (Top 5):")
    print("-"*60)
    
    worst_5_idx = sorted_idx[:5]
    best_5_idx = sorted_idx[-5:]
    
    # Mean features across depth for worst and best wells
    worst_features = X_train[worst_5_idx].mean(axis=(0, 1))  # Mean across wells and depth
    best_features = X_train[best_5_idx].mean(axis=(0, 1))
    all_features = X_train.mean(axis=(0, 1))
    
    feature_names = [
        "GR_1", "GR_2", "GR_3", "GR_4", "GR_5",
        "RT_1", "RT_2", "RT_3", 
        "NPHI_1", "NPHI_2",
        "RHOB_1", "RHOB_2",
        "DT_1", "DT_2",
        "PE_1", "PE_2",
        "CAL_1", "CAL_2",
        "SAND", "DEPTH"
    ]
    
    # Truncate if feature names don't match
    n_features = min(len(feature_names), X_train.shape[2])
    
    print(f"\n{'Feature':<12} {'Worst 5':<12} {'Best 5':<12} {'All Wells':<12} {'Diff (W-B)':<12}")
    print("-"*60)
    
    for i in range(n_features):
        fname = feature_names[i] if i < len(feature_names) else f"Feat_{i}"
        diff = worst_features[i] - best_features[i]
        print(f"{fname:<12} {worst_features[i]:>10.3f}  {best_features[i]:>10.3f}  {all_features[i]:>10.3f}  {diff:>+10.3f}")
    
    # Production analysis
    print("\n📉 PRODUCTION PATTERNS:")
    print("-"*60)
    
    worst_prod = actuals[worst_5_idx]
    best_prod = actuals[best_5_idx]
    
    print(f"Worst-predicted wells avg production: {worst_prod.mean():.2f} (scaled)")
    print(f"Best-predicted wells avg production:  {best_prod.mean():.2f} (scaled)")
    print(f"All wells avg production:             {actuals.mean():.2f} (scaled)")
    
    # Check if worst wells are high or low producers
    if worst_prod.mean() > all_features.mean():
        print("\n⚠️  INSIGHT: Model struggles with HIGH PRODUCERS")
        print("    These wells may have unique reservoir connectivity or completion quality.")
    elif worst_prod.mean() < all_features.mean():
        print("\n⚠️  INSIGHT: Model struggles with LOW PRODUCERS")
        print("    These wells may have barriers, faults, or poor reservoir quality.")
    else:
        print("\n⚠️  INSIGHT: Model struggles with OUTLIERS (both high and low)")
    
    # Error type analysis
    print("\n📊 ERROR DIRECTION:")
    print("-"*60)
    
    over_predictions = np.sum(errors > 0)
    under_predictions = np.sum(errors < 0)
    
    print(f"Over-predictions (pred > actual):  {over_predictions} wells")
    print(f"Under-predictions (pred < actual): {under_predictions} wells")
    
    if over_predictions > under_predictions + 5:
        print("\n⚠️  BIAS: Model tends to OVER-PREDICT")
    elif under_predictions > over_predictions + 5:
        print("\n⚠️  BIAS: Model tends to UNDER-PREDICT")
    else:
        print("\n✅  Model is relatively balanced")
    
    return sorted_idx, errors


if __name__ == "__main__":
    # Load the LOOCV results (you'll need to save these during training)
    # For now, we'll run a quick LOOCV to get predictions
    
    import torch
    import torch.nn as nn
    import sys
    sys.path.append(os.getcwd())
    
    from src.train_augmented import SequenceTransformer, train_loocv_augmented
    
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")
    
    with open("pipeline_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
        train_wells = meta["train_wells"]
    
    print(f"Loaded X_train: {X_train.shape}")
    print(f"Loaded y_train: {y_train.shape}")
    print(f"Running quick LOOCV for error analysis...\n")
    
    # Run LOOCV
    preds, acts = train_loocv_augmented(X_train, y_train, train_wells)
    
    # Analyze errors
    sorted_idx, errors = analyze_errors(preds, acts, X_train, train_wells)
