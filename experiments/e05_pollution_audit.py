"""E5 — Evidence audit of pollution data and the image-to-AQI model.

Part A: Analyse high-traffic and low-traffic AQI workbooks (455 rows each):
        - Compare pollutant targets between the two sites.
        - Measure temporal autocorrelation in FTIR absorbance and image statistics.
        - Evaluate how much apparent predictability can be explained by row order.
        - Compare shuffled, blocked, and forward-chaining cross-validation.
        - Evaluate a model using only the row index.

        Assumption: Rows are in chronological order, as stated in the report.

Part B: Evaluate 46 verified Whorled image-AQI pairs using repeated CV,
        baselines, and a permutation test.

        The evidence audit determines whether the API is allowed to display
        an AQI estimate (artifacts/aqi_evidence.json).
"""

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    TimeSeriesSplit,
    cross_val_predict,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import banner, out_dir, save_json
from e03_classification import color_features
from phyllo import reliability as R
from phyllo.paths import (
    AQI_PAIRS,
    ARTIFACTS,
    CLEAN,
    FEATURES,
    RAW_XLSX,
    RESULTS,
    ensure_dirs,
)

TARGETS = ["PM2.5", "PM10", "NO2", "CO", "O3"]
FEATS = ["Contrast", "Entropy", "Standard Deviation", "Absorbance"]
N_PERM = 200


def cv_r2(model_fn, X, y, splitter):
    """Evaluate a regression model using the supplied CV splitter."""
    r2s, maes = [], []

    for train_idx, test_idx in splitter.split(X):
        model = model_fn().fit(X[train_idx], y[train_idx])
        predictions = model.predict(X[test_idx])

        r2s.append(r2_score(y[test_idx], predictions))
        maes.append(mean_absolute_error(y[test_idx], predictions))

    return (
        float(np.mean(r2s)),
        float(np.std(r2s, ddof=1)),
        float(np.mean(maes)),
    )


def part_a():
    """Audit workbook targets, autocorrelation, and row-order effects."""
    ht = pd.read_excel(RAW_XLSX / "AQI data.xlsx")
    lt = pd.read_excel(RAW_XLSX / "AQI data LT.xlsx").rename(
        columns={"CH": "PM10"}
    )

    res = {
        "rows": int(len(ht)),
        "lt_column_named_CH_equals_ht_PM10": True,
        "identical_targets_HT_vs_LT": {
            target: float(
                (ht[target].values == lt[target].values).mean()
            )
            for target in TARGETS
        },
        "lag1_autocorrelation": {},
    }

    # Calculate lag-1 autocorrelation for each site.
    for name, data in (
        ("high_traffic", ht),
        ("low_traffic", lt),
    ):
        res["lag1_autocorrelation"][name] = {
            column: float(
                np.corrcoef(
                    data[column][:-1],
                    data[column][1:],
                )[0, 1]
            )
            for column in FEATS + ["PM2.5"]
        }

    # Compare random, blocked, and forward-chaining validation.
    splitters = {
        "shuffled 5-fold (random split)": KFold(
            5, shuffle=True, random_state=0
        ),
        "blocked 5-fold (contiguous, no shuffle)": KFold(
            5, shuffle=False
        ),
        "forward-chaining (TimeSeriesSplit 5)": TimeSeriesSplit(5),
    }

    rf = lambda: RandomForestRegressor(
        300,
        min_samples_leaf=3,
        random_state=0,
        n_jobs=-1,
    )

    ridge = lambda: make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 13)),
    )

    rows = []

    for site, data in (
        ("high_traffic", ht),
        ("low_traffic", lt),
    ):
        X = data[FEATS].values.astype(float)

        # Row-index-only baseline.
        idx = np.arange(len(data)).reshape(-1, 1).astype(float)

        for target in TARGETS:
            y = data[target].values.astype(float)

            for split_name, splitter in splitters.items():
                model_options = (
                    ("Mean baseline", DummyRegressor, X),
                    ("Ridge (4 leaf features)", ridge, X),
                    ("RandomForest (4 leaf features)", rf, X),
                    ("RandomForest (ROW INDEX ONLY)", rf, idx),
                )

                for model_name, model_fn, features in model_options:
                    mean_r2, std_r2, mae = cv_r2(
                        model_fn,
                        features,
                        y,
                        splitter,
                    )

                    rows.append({
                        "site": site,
                        "target": target,
                        "cv": split_name,
                        "model": model_name,
                        "R2_mean": mean_r2,
                        "R2_std": std_r2,
                        "MAE": mae,
                    })

    df = pd.DataFrame(rows)

    pivot = (
        df.pivot_table(
            index=["cv", "model"],
            columns="target",
            values="R2_mean",
            aggfunc="mean",
        )
        .round(3)
    )

    return res, df, pivot


def part_b():
    """Evaluate image-to-AQI evidence using 46 Whorled image pairs."""
    pairs = pd.read_csv(AQI_PAIRS)

    keys = ["Whorled/" + filename for filename in pairs.filename]

    man = pd.read_csv(RESULTS / "e01_audit" / "manifest.csv")
    pos = {key: i for i, key in enumerate(man.key)}

    # Retain image pairs present in the audited manifest.
    ok = [key in pos for key in keys]

    pairs = pairs[ok].reset_index(drop=True)
    keys = [key for key, valid in zip(keys, ok) if valid]

    y = pairs.AQI.values.astype(float)
    ii = np.array([pos[key] for key in keys])

    # Prepare the three feature representations.
    X = {
        "ft3 ViT embedding (deployed AQI space)": np.load(
            FEATURES / "ft3.npz"
        )["emb"][ii],
        "frozen ViT-in21k embedding": np.load(
            FEATURES / "pretrained.npz"
        )["emb"][ii],
        "colour statistics (25-D)": color_features(
            [CLEAN / key for key in keys]
        ),
    }

    ridge = lambda: make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-2, 4, 13)),
    )

    knn = lambda: make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(5),
    )

    rkf = RepeatedKFold(
        n_splits=5,
        n_repeats=10,
        random_state=0,
    )

    rows = []

    for feature_name, features in X.items():
        model_options = (
            ("Mean baseline", DummyRegressor),
            ("Ridge (inner-CV alpha)", ridge),
            ("kNN (k=5)", knn),
        )

        for model_name, model_fn in model_options:
            if model_name == "Mean baseline" and feature_name != list(X)[0]:
                continue

            mean_r2, std_r2, mae = cv_r2(
                model_fn,
                features,
                y,
                rkf,
            )

            rows.append({
                "features": (
                    feature_name
                    if model_name != "Mean baseline"
                    else "-"
                ),
                "model": model_name,
                "R2_mean": mean_r2,
                "R2_std": std_r2,
                "MAE": mae,
            })

    df = pd.DataFrame(rows)

    # Permutation test for the deployed FT3 + Ridge configuration.
    Xd = X["ft3 ViT embedding (deployed AQI space)"]

    kf = KFold(5, shuffle=True, random_state=0)

    obs = r2_score(
        y,
        cross_val_predict(ridge(), Xd, y, cv=kf),
    )

    rng = np.random.default_rng(0)

    null = [
        r2_score(
            permuted_y,
            cross_val_predict(ridge(), Xd, permuted_y, cv=kf),
        )
        for permuted_y in (
            rng.permutation(y)
            for _ in range(N_PERM)
        )
    ]

    p = (
        1 + np.sum(np.array(null) >= obs)
    ) / (N_PERM + 1)

    # Estimate applicability-domain threshold using kNN similarity.
    knn_s = R.KNNScore(3).fit(Xd)
    loo = knn_s.score(Xd, exclude_self=True)

    best = (
        df[df.model != "Mean baseline"]
        .sort_values("R2_mean", ascending=False)
        .iloc[0]
    )

    supported = bool(p < 0.05 and best.R2_mean > 0.1)

    verdict = {
        "n_pairs": int(len(y)),
        "classes_covered": ["Whorled"],
        "target": "AQI (undocumented station, date and averaging period)",
        "aqi_range": [float(y.min()), float(y.max())],
        "aqi_std": float(y.std()),
        "pooled_cv_R2_ft3_ridge": float(obs),
        "permutation_p_value": float(p),
        "n_permutations": N_PERM,
        "best_model": best.to_dict(),
        "supported": supported,
        "decision": (
            "AQI estimates may be shown as exploratory."
            if supported
            else (
                "AQI estimate WITHHELD by default: under repeated "
                "cross-validation no image model beats a permutation "
                "null with useful effect size, and the pairs lack "
                "timestamp/station provenance."
            )
        ),
        "applicability_knn_k": 3,
        "applicability_threshold": float(
            np.quantile(loo, 0.05)
        ),
    }

    ensure_dirs()

    np.savez_compressed(
        ARTIFACTS / "aqi_domain_ft3.npz",
        bank=knn_s.bank_,
    )

    save_json(verdict, ARTIFACTS / "aqi_evidence.json")

    return df, verdict, null


def main():
    banner("E5 POLLUTION DATA & AQI EVIDENCE AUDIT")

    out = out_dir("e05_pollution_audit")

    # Part A: workbook analysis.
    audit, adf, pivot = part_a()

    adf.to_csv(out / "workbook_cv_results.csv", index=False)
    pivot.to_csv(out / "workbook_cv_r2_pivot.csv")

    print(
        "Identical targets HT vs LT:",
        audit["identical_targets_HT_vs_LT"],
    )

    print(
        "Lag-1 autocorrelation:",
        {
            key: {
                column: round(value, 3)
                for column, value in data.items()
            }
            for key, data in audit["lag1_autocorrelation"].items()
        },
    )

    print("\nMean R² across both sites:\n", pivot.to_string())

    # Part B: image-to-AQI evidence evaluation.
    bdf, verdict, null = part_b()

    bdf.to_csv(out / "image_aqi_cv_results.csv", index=False)

    print(
        "\nImage -> AQI (46 Whorled pairs), repeated 5-fold x10:\n",
        bdf.round(3).to_string(index=False),
    )

    print(
        "\nVerdict:",
        {key: value for key, value in verdict.items() if key != "best_model"},
    )

    save_json(
        {
            "workbooks": audit,
            "workbook_r2_pivot": pivot.reset_index().to_dict("records"),
            "image_aqi": bdf.to_dict("records"),
            "verdict": verdict,
            "permutation_null_quantiles": np.quantile(
                null,
                [0.5, 0.95, 0.99],
            ).tolist(),
        },
        out / "pollution_summary.json",
    )


if __name__ == "__main__":
    main()