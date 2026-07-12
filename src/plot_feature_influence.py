import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer

from feature_engineering_ensemble import add_physics_features

RANDOM_STATE = 42

RAW_FEATURES_18 = [
    "AI", "SI", "Vp", "Vs", "rho_b", "rho_f", "rho_m",
    "K0", "Kdry", "Kf", "Ksat", "G0", "Gdry", "Gsat",
    "facies", "phi", "perm", "GR"
]

PHYSICS_FEATURES_6 = [
    "Vp_Vs", "poisson", "AI_SI", "mu_rho", "lambda_rho", "brittle_proxy"
]


def load_data():
    logs = pd.read_csv("../Well_log_data_production_wells.csv")
    prod_hist = pd.read_csv("../Production_history_production_wells.csv")

    y_df = prod_hist.groupby("Well_ID")["Cumulative Oil Production, BBL"].max().reset_index()
    y_df = y_df.rename(columns={"Cumulative Oil Production, BBL": "y_3yr_cum_oil"})

    return logs, y_df


def compute_influence(df, feature_cols, target_col):
    X = df[feature_cols].copy()
    y = df[target_col].values

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    scores = mutual_info_regression(X_imp, y, random_state=RANDOM_STATE)
    out = pd.DataFrame({"feature": feature_cols, "influence": scores})
    out = out.sort_values("influence", ascending=False).reset_index(drop=True)
    return out


def plot_ranked_bar(df_ranked, title, out_file, physics_features=None):
    plt.figure(figsize=(12, 8))

    if physics_features is None:
        colors = ["#bf5700"] * len(df_ranked)
    else:
        colors = ["#e8d5c4" if f in physics_features else "#bf5700" for f in df_ranked["feature"]]

    bars = plt.barh(df_ranked["feature"], df_ranked["influence"], color=colors)
    plt.gca().invert_yaxis()
    plt.xlabel("Mutual Information Influence Score")
    plt.ylabel("Feature")
    plt.title(title, fontweight="bold")
    plt.grid(axis="x", alpha=0.3)

    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.001, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)

    if physics_features is not None:
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#bf5700", label="Raw Features"),
            Patch(facecolor="#e8d5c4", label="Physics Features"),
        ]
        plt.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    logs, y_df = load_data()

    logs_with_target = logs.merge(y_df, on="Well_ID", how="inner")

    available_raw = [c for c in RAW_FEATURES_18 if c in logs_with_target.columns]
    raw_ranked = compute_influence(logs_with_target, available_raw, "y_3yr_cum_oil")

    plot_ranked_bar(
        raw_ranked,
        "Ranked Influence of 18 Raw Well-Log Features",
        "../feature_influence_raw_18.png",
        physics_features=None,
    )

    logs_with_physics = add_physics_features(logs_with_target)
    all_features = [c for c in (RAW_FEATURES_18 + PHYSICS_FEATURES_6) if c in logs_with_physics.columns]
    full_ranked = compute_influence(logs_with_physics, all_features, "y_3yr_cum_oil")

    plot_ranked_bar(
        full_ranked,
        "Ranked Influence of 18 Raw + 6 Physics Features",
        "../feature_influence_raw_plus_physics_24.png",
        physics_features=set(PHYSICS_FEATURES_6),
    )

    raw_ranked.to_csv("../feature_influence_raw_18.csv", index=False)
    full_ranked.to_csv("../feature_influence_raw_plus_physics_24.csv", index=False)

    print("Generated:")
    print("- ../feature_influence_raw_18.png")
    print("- ../feature_influence_raw_plus_physics_24.png")
    print("- ../feature_influence_raw_18.csv")
    print("- ../feature_influence_raw_plus_physics_24.csv")


if __name__ == "__main__":
    main()
