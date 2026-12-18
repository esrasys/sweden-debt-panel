"""Thesis methods: multivariate panel clustering with validity indices,
panel unit-root tests, and panel diagnostic tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from statsmodels.tsa.stattools import adfuller


# ---------------------------------------------------------------------------
# 1. Clustering multivariate panel data
# ---------------------------------------------------------------------------
def panel_feature_matrix(p: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """One row per municipality, one column per (variable, year). Each column
    is standardised across municipalities, so a municipality is described by
    its whole multivariate trajectory relative to the others, and common
    shocks (inflation, national trends) drop out."""
    wide = p.pivot(index="municipality", columns="year", values=variables)
    z = (wide - wide.mean()) / wide.std()
    return z.clip(-3, 3)  # winsorise: a few huge debts must not create one-member clusters


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    D = squareform(pdist(X))
    ks = np.unique(labels)
    intra = max(D[np.ix_(labels == k, labels == k)].max() for k in ks)
    inter = min(D[np.ix_(labels == a, labels == b)].min() for a in ks for b in ks if a < b)
    return float(inter / intra)


def cluster_validity(X: np.ndarray, ks=range(2, 9), seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hierarchical clustering (several linkages and distances) and k-means.
    Returns validity indices per method and k, and cophenetic correlations."""
    combos = [("ward", "euclidean"), ("complete", "euclidean"), ("complete", "cityblock"),
              ("average", "euclidean"), ("average", "cityblock")]
    rows, coph = [], []
    for method, metric in combos:
        Z = linkage(X, method=method, metric=metric)
        coph.append({"linkage": method, "distance": metric,
                     "cophenetic_corr": cophenet(Z, pdist(X, metric=metric))[0]})
        for k in ks:
            lab = fcluster(Z, k, criterion="maxclust")
            if len(np.unique(lab)) < 2:
                continue
            rows.append(_indices(X, lab, f"{method}/{metric}", k))
    for k in ks:
        lab = KMeans(k, n_init=20, random_state=seed).fit_predict(X)
        rows.append(_indices(X, lab, "k-means", k))
    return pd.DataFrame(rows), pd.DataFrame(coph)


def _indices(X, lab, method, k):
    return {"method": method, "k": k, "silhouette": silhouette_score(X, lab),
            "calinski_harabasz": calinski_harabasz_score(X, lab),
            "davies_bouldin": davies_bouldin_score(X, lab), "dunn": dunn_index(X, lab),
            "smallest_cluster": int(np.bincount(lab).min() if lab.min() == 0 else np.bincount(lab)[1:].min())}


def final_clusters(X: np.ndarray, k: int, seed: int = 0):
    ward = fcluster(linkage(X, "ward"), k, criterion="maxclust")
    km = KMeans(k, n_init=50, random_state=seed).fit_predict(X)
    return ward, km, adjusted_rand_score(ward, km)


# ---------------------------------------------------------------------------
# 2. Panel unit-root test (Maddala-Wu Fisher-ADF)
# ---------------------------------------------------------------------------
def fisher_adf(p: pd.DataFrame, col: str, regression: str = "c", maxlag: int = 1) -> dict:
    """Run an ADF test per municipality and combine the p-values:
    P = -2 * sum(ln p_i) ~ chi2(2N) under H0 (all series have a unit root)."""
    pv = []
    for _, g in p.groupby("municipality"):
        x = g[col].dropna().to_numpy()
        if len(x) > 8 and np.std(x) > 0:
            pv.append(adfuller(x, maxlag=maxlag, regression=regression, autolag=None, result_object=False)[1])
    pv = np.clip(pv, 1e-10, 1)
    stat = -2 * np.log(pv).sum()
    return {"variable": col, "deterministic": regression, "N": len(pv), "fisher_stat": stat,
            "p_value": stats.chi2.sf(stat, 2 * len(pv)),
            "share_individual_rejections_5pct": float(np.mean(pv < 0.05))}


# ---------------------------------------------------------------------------
# 3. Diagnostics on fixed-effects residuals (as in the PhD)
# ---------------------------------------------------------------------------
def _wide(resid: pd.Series) -> pd.DataFrame:
    return resid.unstack(level=0)  # years x municipalities


def pesaran_cd(resid: pd.Series) -> dict:
    """Pesaran (2004) CD test for cross-sectional dependence. H0: none."""
    W = _wide(resid)
    T, N = W.shape
    C = W.corr().to_numpy()
    iu = np.triu_indices(N, 1)
    cd = np.sqrt(2 * T / (N * (N - 1))) * np.nansum(C[iu])
    return {"test": "Pesaran CD (cross-sectional dependence)", "statistic": cd,
            "p_value": 2 * stats.norm.sf(abs(cd)), "mean_abs_corr": float(np.nanmean(np.abs(C[iu])))}


def wooldridge_ar1(df: pd.DataFrame, y: str, xs: list[str]) -> dict:
    """Wooldridge (2002) test for serial correlation: regress first-differenced
    residuals on their lag; under H0 (no AR(1) in levels) the slope is -0.5."""
    d = df.sort_values(["municipality", "year"]).copy()
    for c in [y] + xs:
        d["d_" + c] = d.groupby("municipality")[c].diff()
    d = d.dropna(subset=["d_" + c for c in [y] + xs])
    X = np.column_stack([d["d_" + c] for c in xs])
    beta, *_ = np.linalg.lstsq(X, d["d_" + y], rcond=None)
    d["e"] = d["d_" + y] - X @ beta
    d["e_l1"] = d.groupby("municipality")["e"].shift(1)
    d = d.dropna(subset=["e_l1"])
    rho = np.polyfit(d["e_l1"], d["e"], 1)[0]
    # cluster-robust SE of rho
    u = d["e"] - rho * d["e_l1"] - (d["e"].mean() - rho * d["e_l1"].mean())
    xc = d["e_l1"] - d["e_l1"].mean()
    meat = pd.DataFrame({"g": d["municipality"], "s": xc * u}).groupby("g")["s"].sum()
    se = np.sqrt((meat ** 2).sum()) / (xc ** 2).sum()
    F = ((rho + 0.5) / se) ** 2
    return {"test": "Wooldridge AR(1) (serial correlation)", "statistic": F, "rho": rho,
            "p_value": stats.f.sf(F, 1, d["municipality"].nunique() - 1)}


def modified_wald(resid: pd.Series) -> dict:
    """Greene's modified Wald test for groupwise heteroskedasticity. H0: equal variances."""
    W = _wide(resid)
    T = W.shape[0]
    s2 = (W ** 2).mean()
    V = ((W ** 2 - s2) ** 2).sum() / (T * (T - 1))
    stat = float((((s2 - s2.mean()) ** 2) / V).sum())
    return {"test": "Modified Wald (groupwise heteroskedasticity)", "statistic": stat,
            "p_value": stats.chi2.sf(stat, W.shape[1])}


def hausman(fe, re) -> dict:
    """Hausman test, FE vs RE, on the common slope coefficients."""
    common = [c for c in fe.params.index if c in re.params.index]
    b = fe.params[common] - re.params[common]
    if float(np.abs(b).max()) < 1e-8:
        return {"test": "Hausman (FE vs RE)", "statistic": np.nan, "p_value": np.nan,
                "note": "FE and RE slopes identical: regressors vary only over time in a balanced panel"}
    V = fe.cov.loc[common, common] - re.cov.loc[common, common]
    stat = float(b @ np.linalg.pinv(V) @ b)
    return {"test": "Hausman (FE vs RE)", "statistic": stat, "p_value": stats.chi2.sf(stat, len(common))}


def breusch_pagan_lm(pooled_resid: pd.Series) -> dict:
    """Breusch-Pagan LM test for random effects. H0: no unit-specific variance."""
    W = _wide(pooled_resid)
    T, N = W.shape
    stat = (N * T / (2 * (T - 1))) * ((W.sum() ** 2).sum() / (W ** 2).to_numpy().sum() - 1) ** 2
    return {"test": "Breusch-Pagan LM (pooled vs panel)", "statistic": float(stat),
            "p_value": stats.chi2.sf(stat, 1)}
