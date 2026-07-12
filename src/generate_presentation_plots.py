import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib.patches import Circle
import sys

# Import feature engineering
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.feature_engineering_ensemble import aggregate_well_features, add_sand_features, add_spatial_knn_features
from xgboost import XGBRegressor

print("Generating enhanced plots...")

# Create directory
os.makedirs('presentation_plots', exist_ok=True)

# Styling Constants
BURNT_ORANGE = '#BF5700'
WARM_CREAM = '#FDF6F0'
WHITE = '#FFFFFF'
ENGINEERED_COLOR = '#803A00' # Darker orange for engineered
RAW_COLOR = '#FF8C42' # Lighter orange for raw to show contrast

# Matplotlib global settings for presentation quality
plt.rcParams['axes.facecolor'] = WHITE
plt.rcParams['figure.facecolor'] = WHITE
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['text.color'] = '#333333'
plt.rcParams['axes.labelcolor'] = '#333333'
plt.rcParams['xtick.color'] = '#333333'
plt.rcParams['ytick.color'] = '#333333'

# 1. Load Data
print("Loading data...")
train_logs = pd.read_csv('Well_log_data_production_wells.csv')
test_logs = pd.read_csv('Well_log_data_preproduction_wells.csv')
prod_history = pd.read_csv('Production_history_production_wells.csv')
sand_map = np.load('2d_sand_proportion.npy')

# Process production data (get max cumulative oil per well)
prod_history['Date'] = pd.to_datetime(prod_history['Date'], format='%Y-%b-%d %H:%M:%S')
cum_oil = prod_history.groupby('Well_ID')['Cumulative Oil Production, BBL'].max().reset_index()

# Extract coordinates boundaries
x_min, x_max = pd.concat([train_logs['X'], test_logs['X']]).min(), pd.concat([train_logs['X'], test_logs['X']]).max()
y_min, y_max = pd.concat([train_logs['Y'], test_logs['Y']]).min(), pd.concat([train_logs['Y'], test_logs['Y']]).max()

# -------------------------------------------------------------------------------------
# Plot 1. Production Distribution (Side-by-Side Raw vs Log1p)
# -------------------------------------------------------------------------------------
print("Generating Production Distribution...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Left: Raw Production
ax1.set_facecolor(WARM_CREAM)
sns.histplot(cum_oil['Cumulative Oil Production, BBL'] / 1e6, bins=20, color=BURNT_ORANGE, kde=True, ax=ax1, edgecolor='white')
ax1.set_title('Raw Cumulative Oil (Million BBL)', fontsize=14, fontweight='bold', color=BURNT_ORANGE)
ax1.set_xlabel('Cumulative Oil (Million BBL)', fontsize=12)
ax1.set_ylabel('Number of Wells', fontsize=12)

outlier_val = cum_oil['Cumulative Oil Production, BBL'].max() / 1e6
ax1.annotate(f'Outlier: {outlier_val:.1f}M', 
             xy=(outlier_val, 1), 
             xytext=(outlier_val-10, 5),
             arrowprops=dict(facecolor='#333333', arrowstyle='->', lw=1.5),
             fontsize=10, fontweight='bold')

# Right: Log1p Production
ax2.set_facecolor(WARM_CREAM)
log_prod = np.log1p(cum_oil['Cumulative Oil Production, BBL'])
sns.histplot(log_prod, bins=20, color=BURNT_ORANGE, kde=True, ax=ax2, edgecolor='white')
ax2.set_title('Log1p Transformed Production', fontsize=14, fontweight='bold', color=BURNT_ORANGE)
ax2.set_xlabel('Log1p(Cumulative Oil)', fontsize=12)
ax2.set_ylabel('Number of Wells', fontsize=12)

plt.suptitle('Distribution of 3-Year Cumulative Oil Production', fontsize=18, fontweight='bold', color='#333333')
plt.tight_layout()
plt.savefig('presentation_plots/1_production_distribution.png', dpi=300)
plt.close()

# -------------------------------------------------------------------------------------
# Plot 2. Missing Data Heatmap
# -------------------------------------------------------------------------------------
print("Generating Missing Data Heatmap...")
plt.figure(figsize=(12, 8))
sns.heatmap(train_logs.isnull(), cbar=False, cmap=sns.color_palette(["#E0E0E0", BURNT_ORANGE]), yticklabels=False)
plt.title('Potentially MNAR: Systematic Missing Logging Data', fontsize=16, fontweight='bold', color=BURNT_ORANGE)
plt.xlabel('Features', fontsize=12)
plt.ylabel('Depth Samples (Unordered)', fontsize=12)
plt.tight_layout()
plt.savefig('presentation_plots/2_missing_data_heatmap.png', dpi=300)
plt.close()

# -------------------------------------------------------------------------------------
# Plot 3. Spatial Well Map with kNN Circles
# -------------------------------------------------------------------------------------
print("Generating Spatial Well Map...")
fig, ax = plt.subplots(figsize=(12, 10))

ax.imshow(sand_map.T, origin='lower', cmap='YlOrBr', alpha=0.8, extent=[x_min, x_max, y_min, y_max], aspect='auto')
cb = plt.colorbar(ax.images[0], label='Sand Proportion')
cb.ax.yaxis.label.set_color('#333333')
cb.ax.tick_params(colors='#333333')

# Plot Train Wells
train_coords = train_logs.groupby('Well_ID')[['X', 'Y']].first()
ax.scatter(train_coords['X'], train_coords['Y'], c=BURNT_ORANGE, s=80, edgecolors='white', label='Production Wells (Train)', zorder=5)

# Plot Test Wells
test_coords = test_logs.groupby('Well_ID')[['X', 'Y']].first()
ax.scatter(test_coords['X'], test_coords['Y'], c='white', s=80, edgecolors=BURNT_ORANGE, linewidth=2, label='Preproduction Wells (Test)', zorder=5)

# Add circles for kNN neighborhood of a sample test well
sample_well = test_coords.iloc[0]  # Take first test well
circle_k5 = Circle((sample_well['X'], sample_well['Y']), 15, color='#333333', fill=False, linestyle='--', linewidth=2, label='k=5 Neighborhood')
circle_k50 = Circle((sample_well['X'], sample_well['Y']), 50, color='#333333', fill=False, linestyle=':', linewidth=2, label='k=50 Neighborhood')
ax.add_patch(circle_k5)
ax.add_patch(circle_k50)

ax.set_title('Spatial Well Map: Highlighting Multi-Scale kNN Concept', fontsize=16, fontweight='bold', color=BURNT_ORANGE)
ax.set_xlabel('X Coordinate', fontsize=12)
ax.set_ylabel('Y Coordinate', fontsize=12)
ax.legend(loc='upper right', frameon=True, facecolor=WARM_CREAM, edgecolor='#333333')
plt.tight_layout()
plt.savefig('presentation_plots/3_spatial_well_map.png', dpi=300)
plt.close()

# -------------------------------------------------------------------------------------
# Plot 4. Feature Importance (XGBoost)
# -------------------------------------------------------------------------------------
print("Generating Feature Importance...")

# Build features following Jarvis pipeline
train_agg = aggregate_well_features(train_logs)
test_agg = aggregate_well_features(test_logs)

train_sand = add_sand_features(train_agg, sand_map, x_min, x_max, y_min, y_max)
test_sand = add_sand_features(test_agg, sand_map, x_min, x_max, y_min, y_max)

train_final, test_final = add_spatial_knn_features(train_sand, test_sand, k_neighbors_list=[5, 10, 20, 50])

# Merge target
train_merged = train_final.merge(cum_oil, on='Well_ID')

# Define raw vs engineered
features_to_use = [c for c in train_merged.columns if c not in ['Well_ID', 'Cumulative Oil Production, BBL']]
raw_features = [c for c in features_to_use if c in train_logs.columns] + \
               [c + "_mean" for c in train_logs.columns if c not in ['X', 'Y', 'Z', 'Depth_m', 'Well_ID']] + \
               [c + "_std" for c in train_logs.columns if c not in ['X', 'Y', 'Z', 'Depth_m', 'Well_ID']] + \
               [c + "_min" for c in train_logs.columns if c not in ['X', 'Y', 'Z', 'Depth_m', 'Well_ID']] + \
               [c + "_max" for c in train_logs.columns if c not in ['X', 'Y', 'Z', 'Depth_m', 'Well_ID']] + \
               [c + "_p10" for c in train_logs.columns if c not in ['X', 'Y', 'Z', 'Depth_m', 'Well_ID']] + \
               [c + "_p90" for c in train_logs.columns if c not in ['X', 'Y', 'Z', 'Depth_m', 'Well_ID']]

engineered_features = [c for c in features_to_use if c not in raw_features and c not in ['X', 'Y', 'Z']]

X = train_merged[features_to_use]
# Impute with 0 for XGBoost
X = X.fillna(0.0)
y = np.log1p(train_merged['Cumulative Oil Production, BBL'])

# Fit basic lightweight XGBoost
xgb = XGBRegressor(n_estimators=200, max_depth=4, random_state=42)
xgb.fit(X, y)

# Get top 20 Feature importances
importances = pd.Series(xgb.feature_importances_, index=X.columns).sort_values(ascending=False).head(20)

plt.figure(figsize=(14, 10))
# Assign colors line by line to bypass sns palette warning
colors = [ENGINEERED_COLOR if feat in engineered_features else RAW_COLOR for feat in importances.index]
sns.barplot(x=importances.values, y=importances.index, palette=colors, hue=importances.index, dodge=False, legend=False)

# Add average lines
raw_avg = pd.Series(xgb.feature_importances_, index=X.columns)[[f for f in X.columns if f in raw_features]].mean()
eng_avg = pd.Series(xgb.feature_importances_, index=X.columns)[[f for f in X.columns if f in engineered_features]].mean()

plt.axvline(x=raw_avg, color=RAW_COLOR, linestyle='--', linewidth=2, label=f'Avg Raw Log Importance')
plt.axvline(x=eng_avg, color=ENGINEERED_COLOR, linestyle='--', linewidth=2, label=f'Avg Engineered Importance')

# Custom legend for colors
import matplotlib.patches as mpatches
eng_patch = mpatches.Patch(color=ENGINEERED_COLOR, label='Engineered / Physics / Sand Features')
raw_patch = mpatches.Patch(color=RAW_COLOR, label='Raw Well Logs')
handles, labels = plt.gca().get_legend_handles_labels()
plt.legend(handles=[eng_patch, raw_patch] + handles, loc='lower right', frameon=True, facecolor=WARM_CREAM)

plt.title('Top 20 XGBoost Feature Importances (Gain)', fontsize=16, fontweight='bold', color=BURNT_ORANGE)
plt.xlabel('Relative Feature Importance', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.tight_layout()
plt.savefig('presentation_plots/4_feature_importances.png', dpi=300)
plt.close()

print("All enhanced plots generated successfully in 'presentation_plots' directory!")
