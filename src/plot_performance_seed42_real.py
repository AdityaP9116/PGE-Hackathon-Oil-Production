import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_validate, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score

from generate_submission import (
    prepare_data_pipeline,
    GroupStackingRegressor,
    ttr,
)

RANDOM_STATE = 42


def generate_performance_plots(y_true, y_pred, rmse, r2):
    y_true_M = y_true / 1e6
    y_pred_M = y_pred / 1e6

    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.scatter(y_true_M, y_pred_M, alpha=0.7, s=80, color="#bf5700", edgecolor="white", linewidth=0.5)
    min_val = min(y_true_M.min(), y_pred_M.min())
    max_val = max(y_true_M.max(), y_pred_M.max())
    ax1.plot([min_val, max_val], [min_val, max_val], "--", lw=2, color="#444444", label="Perfect Prediction")
    ax1.set_xlabel("Actual 3-Year Cumulative Oil Production (Million BBL)")
    ax1.set_ylabel("Predicted 3-Year Cumulative Oil Production (Million BBL)")
    ax1.set_title(f"Seed 42 Real OOF Performance\nRMSE: {rmse:,.0f} BBL | R²: {r2:.4f}", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")
    plt.tight_layout()
    pred_vs_actual_file = "../prediction_vs_actual_seed_42_real_oof.png"
    plt.savefig(pred_vs_actual_file, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    residuals_M = y_true_M - y_pred_M
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.scatter(y_pred_M, residuals_M, alpha=0.7, s=80, color="#e8d5c4", edgecolor="#bf5700", linewidth=0.5)
    ax2.axhline(y=0, color="#444444", linestyle="--", lw=2, label="Zero Residual")
    ax2.set_xlabel("Predicted 3-Year Cumulative Oil Production (Million BBL)")
    ax2.set_ylabel("Residuals (Actual - Predicted, Million BBL)")
    ax2.set_title("Residuals vs Predicted (Real OOF)", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    residual_stats = (
        f"Mean Residual: {residuals_M.mean():.3f}M BBL\n"
        f"Std Residual: {residuals_M.std():.3f}M BBL\n"
        f"Max |Residual|: {abs(residuals_M).max():.3f}M BBL"
    )
    ax2.text(
        0.02,
        0.98,
        residual_stats,
        transform=ax2.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.8),
    )
    plt.tight_layout()
    residuals_file = "../residuals_vs_predicted_seed_42_real_oof.png"
    plt.savefig(residuals_file, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved: {pred_vs_actual_file}")
    print(f"Saved: {residuals_file}")


def main():
    np.random.seed(RANDOM_STATE)

    X_prod, _, y_df = prepare_data_pipeline()
    train_df = X_prod.merge(y_df, on="Well_ID", how="inner")

    feature_cols_all = [c for c in train_df.columns if c not in ["Well_ID", "y_3yr_cum_oil"]]
    X = train_df[feature_cols_all]
    y = train_df["y_3yr_cum_oil"].values
    groups = train_df["Well_ID"].values

    ranker = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    ranker.fit(X_imp, y)
    top_k_cols = pd.Series(ranker.feature_importances_, index=X.columns).sort_values(ascending=False).head(50).index.tolist()

    X = X[top_k_cols].reset_index(drop=True)
    groups_series = pd.Series(groups, index=X.index, name="groups")

    tree_pre = SimpleImputer(strategy="median")
    lin_pre = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])

    lgbm_base = Pipeline([
        ("pre", tree_pre),
        ("m", ttr(lgb.LGBMRegressor(n_estimators=2500, learning_rate=0.02, num_leaves=64, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1))),
    ])
    hgbr_base = Pipeline([("pre", tree_pre), ("m", ttr(HistGradientBoostingRegressor(random_state=RANDOM_STATE)))])
    et_base = Pipeline([("pre", tree_pre), ("m", ttr(ExtraTreesRegressor(n_estimators=1200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)))])

    stacker = GroupStackingRegressor(
        base_estimators=[("LGBM", lgbm_base), ("HGBR", hgbr_base), ("ET", et_base)],
        meta_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=GroupKFold(n_splits=5),
        groups_series=groups_series,
        n_jobs=-1,
    )

    ensemble_candidates = {
        "STACK": stacker,
        "XGBoost": Pipeline([
            ("pre", tree_pre),
            ("m", ttr(xgb.XGBRegressor(n_estimators=7000, learning_rate=0.01, max_depth=4, subsample=0.75, colsample_bytree=0.75, reg_lambda=3.0, objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1))),
        ]),
        "BayesRidge": Pipeline([("pre", lin_pre), ("m", ttr(BayesianRidge(compute_score=True)))]),
    }

    gkf = GroupKFold(n_splits=5)
    stats = []
    oof_predictions = {}

    for name, model in ensemble_candidates.items():
        n_jobs_cv = 1 if name == "STACK" else -1
        scores = cross_validate(model, X, y, cv=gkf, groups=groups, scoring="neg_root_mean_squared_error", n_jobs=n_jobs_cv)
        rmses = -scores["test_score"]
        stats.append({"model": name, "mean": np.mean(rmses), "std": np.std(rmses)})
        oof_predictions[name] = cross_val_predict(model, X, y, cv=gkf, groups=groups, n_jobs=n_jobs_cv)

    stats_df = pd.DataFrame(stats)
    stats_df["inv_score"] = 1.0 / (stats_df["mean"] + stats_df["std"])
    stats_df["weight"] = stats_df["inv_score"] / stats_df["inv_score"].sum()

    weights = stats_df.set_index("model")["weight"]
    oof_ensemble = np.zeros(len(y))
    for name, pred in oof_predictions.items():
        oof_ensemble += weights[name] * pred

    rmse = np.sqrt(mean_squared_error(y, oof_ensemble))
    r2 = r2_score(y, oof_ensemble)

    print("Real Seed-42 OOF Metrics")
    print(f"RMSE: {rmse:,.0f} BBL")
    print(f"R²: {r2:.4f}")

    generate_performance_plots(y, oof_ensemble, rmse, r2)


if __name__ == "__main__":
    main()
