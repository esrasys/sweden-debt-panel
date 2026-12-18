"""Robustness check: remove outlier municipalities, redo the clustering and
the model, and compare with the main results.

Outlier rule: at least 8 of a municipality's 48 values (3 variables x 16
years) lie more than 3 standard deviations from the cross-municipality mean
of that year (before any capping).

Usage:  python robustness_outliers.py      (run after run_analysis.py)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent / "src"))
import data as D  # noqa: E402
import methods as M  # noqa: E402

OUT = Path("reports")
VARS = ["debtors_per_1000", "garnished_share", "log_debt_per_debtor"]
NAMES = ["Low stress", "Medium stress", "High stress"]


def raw_z(p):
    wide = p.pivot(index="municipality", columns="year", values=VARS)
    return (wide - wide.mean()) / wide.std()


def features_uncapped(p):
    return raw_z(p)


def name_clusters(p, lab):
    p25 = p[p.year == 2025].set_index("municipality")
    order = p25.groupby(lab)["debtors_per_1000"].median().sort_values().index
    return lab.map(dict(zip(order, NAMES)))


def fit_slopes(p, cl):
    p = p.copy()
    in_force = lambda y: D.POLICY_RATE.get(y - 1, np.nan)  # noqa: E731
    p["rate"] = p["year"].map(lambda y: (in_force(y) + in_force(y - 1)) / 2)
    p["trend"] = p["year"] - 2010
    p["cluster"] = p["municipality"].map(cl)
    q = p.dropna(subset=["rate"]).set_index(["municipality", "year"])
    X = q[["trend"]].copy()
    for c in NAMES:
        X[c] = q["rate"] * (q["cluster"] == c)
    f = PanelOLS(q["log_debtors"], X, entity_effects=True).fit(cov_type="kernel", kernel="bartlett")
    common = PanelOLS(q["log_debtors"], q[["rate", "trend"]], entity_effects=True).fit(
        cov_type="kernel", kernel="bartlett")
    d = f.params["Low stress"] - f.params["High stress"]
    se = np.sqrt(f.cov.loc["Low stress", "Low stress"] + f.cov.loc["High stress", "High stress"]
                 - 2 * f.cov.loc["Low stress", "High stress"])
    return f, common, d, 2 * stats.norm.sf(abs(d / se))


def main():
    p = D.load_panel()
    z = raw_z(p)
    n_extreme = (z.abs() > 3).sum(axis=1)
    outliers = n_extreme[n_extreme >= 8].sort_values(ascending=False)

    prof = p[p.year == 2025].set_index("municipality").loc[outliers.index,
                                                           ["county", "debtors", "debtors_per_1000",
                                                            "garnished_share", "debt_per_debtor_k"]]
    prof.insert(0, "extreme_values_of_48", outliers)
    prof.round(3).to_csv(OUT / "outliers_profile.csv")

    rows, results = [], {}
    for label, data, capped in [("All 290 (capped at ±3 SD)", p, True),
                                ("All 290 (no capping)", p, False),
                                (f"Without {len(outliers)} outliers (no capping)",
                                 p[~p.municipality.isin(outliers.index)], False)]:
        X = M.panel_feature_matrix(data, VARS) if capped else features_uncapped(data)
        validity, _ = M.cluster_validity(X.to_numpy())
        validity.insert(0, "sample", label)
        rows.append(validity)
        _, km, ari = M.final_clusters(X.to_numpy(), 3)
        lab = name_clusters(data, pd.Series(km, index=X.index))
        f, common, d, pd_ = fit_slopes(data, lab)
        results[label] = {"lab": lab, "ari_ward_kmeans": ari, "fit": f, "common": common,
                          "diff": d, "diff_p": pd_, "validity": validity}

    v = pd.concat(rows, ignore_index=True)
    v.round(4).to_csv(OUT / "cluster_validity_outlier_check.csv", index=False)

    # print summary
    print("Outliers:\n", prof.round(3).to_string())
    for label, r in results.items():
        vv = r["validity"]
        print(f"\n== {label}")
        print(vv.pivot(index="k", columns="method", values="silhouette").round(3).to_string())
        print("smallest cluster:\n", vv.pivot(index="k", columns="method", values="smallest_cluster").to_string())
        km3 = vv[(vv.method == "k-means") & (vv.k == 3)].iloc[0]
        print(f"k-means k=3: silhouette {km3.silhouette:.3f}, CH {km3.calinski_harabasz:.1f}, "
              f"DB {km3.davies_bouldin:.3f}; ARI Ward vs k-means {r['ari_ward_kmeans']:.3f}")
        print("cluster sizes:", r["lab"].value_counts().reindex(NAMES).to_dict())
        print("rate slopes %/pp:", {c: round(100 * (np.exp(r['fit'].params[c]) - 1), 2) for c in NAMES},
              "| common:", round(100 * r["common"].params["rate"], 2),
              f"| low-high diff {r['diff']:.4f} p={r['diff_p']:.4f}")

    base = results["All 290 (capped at ±3 SD)"]["lab"]
    new = results[f"Without {len(outliers)} outliers (no capping)"]["lab"]
    common_idx = new.index
    print("\nARI main clusters vs clusters without outliers (281 common):",
          round(adjusted_rand_score(base.loc[common_idx], new), 3))
    moved = pd.crosstab(base.loc[common_idx], new, rownames=["main"], colnames=["without outliers"])
    print(moved)
    moved.to_csv(OUT / "cluster_crosstab_outlier_check.csv")


if __name__ == "__main__":
    main()
