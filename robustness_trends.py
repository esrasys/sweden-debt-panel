"""Robustness check: does the cluster difference in rate sensitivity survive
separate trends per cluster, first differences, and dropping the 2022-25 shock?

Usage:  python robustness_trends.py     (writes reports/robustness_trends.csv)
"""
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats

CLUSTERS = ["Low stress", "Medium stress", "High stress"]
RATE = "policy_rate_in_force_2y"


def fit(df, label, own_trend, first_diff=False):
    d = df.sort_values(["municipality", "year"]).copy()
    y, x = "log_debtors", RATE
    if first_diff:
        g = d.groupby("municipality")
        d["dy"], d["dx"] = g[y].diff(), g[x].diff()
        y, x = "dy", "dx"
    d = d.dropna(subset=[y, x])
    # In first differences a linear trend becomes a constant.
    time = pd.Series(1.0, index=d.index) if first_diff else d["trend"].astype(float)
    cols = []
    for c in CLUSTERS:
        member = (d["cluster"] == c).astype(float)
        d[f"rate:{c}"] = d[x] * member
        cols.append(f"rate:{c}")
        if own_trend:
            d[f"trend:{c}"] = time * member
            cols.append(f"trend:{c}")
    if not own_trend:
        d["common"] = time
        cols.append("common")
    q = d.set_index(["municipality", "year"])
    res = PanelOLS(q[y], q[cols], entity_effects=not first_diff).fit(
        cov_type="kernel", kernel="bartlett")  # Driscoll-Kraay
    a, b = "rate:Low stress", "rate:High stress"
    diff = res.params[a] - res.params[b]
    se = np.sqrt(res.cov.loc[a, a] + res.cov.loc[b, b] - 2 * res.cov.loc[a, b])
    row = {"model": label}
    for c in CLUSTERS:
        row[f"{c}, % per pp"] = 100 * (np.exp(res.params[f"rate:{c}"]) - 1)
        row[f"{c}, p"] = res.pvalues[f"rate:{c}"]
    row["low minus high, p"] = 2 * stats.norm.sf(abs(diff / se))
    return row


def main():
    p = pd.read_csv("data/sweden_debt_panel_2010_2025.csv")
    out = pd.DataFrame([
        fit(p, "Published model (common trend)", False),
        fit(p, "Separate trend per cluster", True),
        fit(p, "First differences", False, True),
        fit(p, "First differences, separate trends", True, True),
        fit(p[p.year <= 2021], "Separate trends, data to 2021 only", True),
    ])
    out.round(4).to_csv("reports/robustness_trends.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
