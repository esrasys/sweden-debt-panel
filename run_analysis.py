"""Household debt stress in Swedish municipalities, 2010-2025.

The same steps as my PhD (multivariate panel clustering -> panel unit roots ->
fixed-effects model with Driscoll-Kraay errors -> diagnostics), applied to
Kronofogden debt data, plus a simple macro stress scenario.

Usage:  python run_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent / "src"))
import data as D  # noqa: E402
import methods as M  # noqa: E402

OUT, FIG = Path("reports"), Path("reports/figures")
K = 3
CLUSTER_VARS = ["debtors_per_1000", "garnished_share", "log_debt_per_debtor"]
COLORS = ["#1f4e79", "#e07b39", "#6a9f58"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})

# Adverse scenario versus 2025: a repeat of the 2022-23 rate shock (0% -> 4%).
RATE_SHOCK_PP = 4.0


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    p = D.load_panel()
    # The rate decided by year-end t-1 is the rate households pay during year t.
    # Debts reach Kronofogden with a delay, so the driver is the average rate
    # in force over the current and previous year (chosen by fit; see README).
    in_force = lambda y: D.POLICY_RATE.get(y - 1, np.nan)  # noqa: E731
    p["policy_rate_in_force"] = p["year"].map(lambda y: (in_force(y) + in_force(y - 1)) / 2)
    p["trend"] = p["year"] - 2010
    res = {"municipalities": int(p["municipality"].nunique()), "years": [int(p.year.min()), int(p.year.max())]}

    # ---- 1. clustering -----------------------------------------------------
    X = M.panel_feature_matrix(p, CLUSTER_VARS)
    validity, coph = M.cluster_validity(X.to_numpy())
    validity.round(4).to_csv(OUT / "cluster_validity.csv", index=False)
    coph.round(4).to_csv(OUT / "cophenetic_correlation.csv", index=False)
    ward, km, ari = M.final_clusters(X.to_numpy(), K)
    lab = pd.Series(km, index=X.index)
    # name clusters by their 2025 debt rate, low -> high
    p25 = p[p.year == 2025].set_index("municipality")
    order = p25.groupby(lab)["debtors_per_1000"].median().sort_values().index
    names = dict(zip(order, ["Low stress", "Medium stress", "High stress"]))
    p["cluster"] = p["municipality"].map(lab).map(names)
    res["cluster_ari_ward_vs_kmeans"] = round(ari, 3)
    res["chosen"] = validity[(validity.method == "k-means") & (validity.k == K)].round(3).to_dict("records")[0]

    prof = profile(p)
    prof.to_csv(OUT / "cluster_profiles.csv")
    members = p[p.year == 2025][["county", "municipality", "cluster", "debtors_per_1000"]]
    members.sort_values(["cluster", "debtors_per_1000"]).round(1).to_csv(OUT / "cluster_members.csv", index=False)

    # ---- 2. panel unit roots ----------------------------------------------
    p["d_log_debtors"] = p.groupby("municipality")["log_debtors"].diff()
    ur = pd.DataFrame([M.fisher_adf(p, "log_debtors", "c"), M.fisher_adf(p, "log_debtors", "ct"),
                       M.fisher_adf(p, "d_log_debtors", "c")])

    # ---- 3. model choice: pooled vs FE vs RE -------------------------------
    df = p.dropna(subset=["policy_rate_in_force"]).copy()
    q = df.set_index(["municipality", "year"])
    xs = ["unemployment", "policy_rate_in_force", "trend"]
    pooled = PooledOLS(q["log_debtors"], q[xs].assign(const=1.0)).fit()
    fe = PanelOLS(q["log_debtors"], q[xs], entity_effects=True).fit()
    re = RandomEffects(q["log_debtors"], q[xs].assign(const=1.0)).fit()
    tests = [M.breusch_pagan_lm(pooled.resids), M.hausman(fe, re),
             M.pesaran_cd(fe.resids), M.wooldridge_ar1(df, "log_debtors", xs), M.modified_wald(fe.resids)]

    # ---- 4. FE with Driscoll-Kraay SEs: common and per-cluster slopes ------
    fe_dk = PanelOLS(q["log_debtors"], q[xs], entity_effects=True).fit(cov_type="kernel", kernel="bartlett")
    inter = q[["trend"]].copy()
    for c in names.values():
        m = (q["cluster"] == c).astype(float)
        inter[f"policy_rate:{c}"] = q["policy_rate_in_force"] * m
    fe_cl = PanelOLS(q["log_debtors"], inter, entity_effects=True).fit(cov_type="kernel", kernel="bartlett")
    coef = pd.DataFrame({"coef": fe_dk.params, "dk_se": fe_dk.std_errors, "p_value": fe_dk.pvalues,
                         "ols_se": fe.std_errors})
    fe_final = PanelOLS(q["log_debtors"], q[["policy_rate_in_force", "trend"]], entity_effects=True).fit(
        cov_type="kernel", kernel="bartlett")
    coef_final = pd.DataFrame({"coef": fe_final.params, "dk_se": fe_final.std_errors, "p_value": fe_final.pvalues})
    backtest = national_fit(df, fe_final)
    coef_cl = pd.DataFrame({"coef": fe_cl.params, "dk_se": fe_cl.std_errors, "p_value": fe_cl.pvalues})
    # Wald test: is the Low-stress (metro) slope different from the High-stress slope?
    a, b = "policy_rate:Low stress", "policy_rate:High stress"
    diff = fe_cl.params[a] - fe_cl.params[b]
    se_d = np.sqrt(fe_cl.cov.loc[a, a] + fe_cl.cov.loc[b, b] - 2 * fe_cl.cov.loc[a, b])
    res["slope_diff_low_minus_high"] = {"diff": round(float(diff), 4), "dk_se": round(float(se_d), 4),
                                        "p_value": round(float(2 * stats.norm.sf(abs(diff / se_d))), 4)}

    # cointegration check: are FE residuals stationary? (Fisher-ADF on residuals)
    r = fe_dk.resids.rename("resid").reset_index()
    ur = pd.concat([ur, pd.DataFrame([M.fisher_adf(r, "resid", "n")])], ignore_index=True)

    # robustness: first differences
    df["d_unemployment"] = df.groupby("municipality")["unemployment"].diff()
    df["d_rate"] = df.groupby("municipality")["policy_rate_in_force"].diff()
    qd = df.dropna(subset=["d_log_debtors", "d_unemployment", "d_rate"]).set_index(["municipality", "year"])
    fd = PanelOLS(qd["d_log_debtors"], qd[["d_unemployment", "d_rate"]].assign(const=1.0)).fit(
        cov_type="kernel", kernel="bartlett")

    # ---- 5. stress scenario ------------------------------------------------
    stress = scenario(fe_cl, p25.assign(cluster=p25.index.map(lab).map(names)), names)

    # ---- outputs -----------------------------------------------------------
    ur.round(4).to_csv(OUT / "panel_unit_roots.csv", index=False)
    pd.DataFrame(tests).round(4).to_csv(OUT / "panel_diagnostics.csv", index=False)
    coef.round(4).to_csv(OUT / "fe_driscoll_kraay.csv")
    coef_cl.round(4).to_csv(OUT / "fe_cluster_slopes.csv")
    coef_final.round(4).to_csv(OUT / "fe_final_model.csv")
    backtest.round(0).to_csv(OUT / "national_fit.csv")
    stress.round(1).to_csv(OUT / "stress_scenario.csv")
    res.update({"fe_within_r2_with_unemployment": round(fe_dk.rsquared_within, 3),
                "fe_within_r2_final": round(fe_final.rsquared_within, 3),
                "fe_within_r2_cluster_slopes": round(fe_cl.rsquared_within, 3),
                "national_fit_mape_pct": round(float((100 * (backtest.fitted / backtest.actual - 1)).abs().mean()), 2), "fd_params": fd.params.round(4).to_dict(),
                "fd_pvalues": fd.pvalues.round(4).to_dict()})
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))

    figures(p, X, lab, names, validity, coef_cl, stress, backtest)
    amounts = debt_amount_figure()
    res["debt_amounts_bn_sek"] = {int(y): {k: round(float(v), 1) for k, v in r.items()}
                                  for y, r in amounts.loc[[2010, 2021, 2022, 2025]].iterrows()}
    for name, t in [("profiles", prof), ("unit roots", ur), ("diagnostics", pd.DataFrame(tests)),
                    ("FE + DK", coef), ("final", coef_final), ("cluster slopes", coef_cl), ("stress", stress),
                    ("national fit", backtest)]:
        print(f"\n== {name}\n{t.round(4).to_string()}")
    print(json.dumps(res, indent=1, default=float))


def profile(p: pd.DataFrame) -> pd.DataFrame:
    g25 = p[p.year == 2025].groupby("cluster")
    g10 = p[p.year == 2010].groupby("cluster")
    out = pd.DataFrame({
        "municipalities": g25.size(),
        "adults_2025": g25["pop_2025"].sum().round(0),
        "debtors_2025": g25["debtors"].sum(),
        "median_debtors_per_1000_2025": g25["debtors_per_1000"].median(),
        "median_garnished_share_2025": g25["garnished_share"].median(),
        "median_debt_per_debtor_kSEK_2025": g25["debt_per_debtor_k"].median(),
        "debtor_change_2010_2025_pct": 100 * (g25["debtors"].sum() / g10["debtors"].sum() - 1),
    })
    return out.round(3)


def scenario(fe_cl, p25: pd.DataFrame, names: dict) -> pd.DataFrame:
    """Effect of the rate shock per cluster, with a 95% Driscoll-Kraay interval."""
    rows = []
    for c in names.values():
        b, se = fe_cl.params[f"policy_rate:{c}"], fe_cl.std_errors[f"policy_rate:{c}"]
        base = p25.loc[p25["cluster"] == c, "debtors"].sum()
        eff = RATE_SHOCK_PP * b
        rows.append({"cluster": c, "debtors_2025": base,
                     "pct_per_1pp": 100 * (np.exp(b) - 1),
                     "change_pct": 100 * (np.exp(eff) - 1),
                     "ci_lo_pct": 100 * (np.exp(eff - 1.96 * RATE_SHOCK_PP * se) - 1),
                     "ci_hi_pct": 100 * (np.exp(eff + 1.96 * RATE_SHOCK_PP * se) - 1),
                     "extra_debtors": base * (np.exp(eff) - 1)})
    s = pd.DataFrame(rows).set_index("cluster")
    s.loc["Sweden"] = [s.debtors_2025.sum(), np.nan, 100 * s.extra_debtors.sum() / s.debtors_2025.sum(),
                       np.nan, np.nan, s.extra_debtors.sum()]
    return s


def national_fit(df: pd.DataFrame, fe) -> pd.DataFrame:
    """Back-test: sum fitted municipal debtors to a national series."""
    f = df.set_index(["municipality", "year"]).copy()
    f["fitted"] = np.exp(fe.fitted_values["fitted_values"] + fe.estimated_effects["estimated_effects"])
    out = f.groupby("year")[["debtors", "fitted"]].sum()
    return out.rename(columns={"debtors": "actual"})


def figures(p, X, lab, names, validity, coef_cl, stress, backtest):
    order = ["Low stress", "Medium stress", "High stress"]
    col = dict(zip(order, COLORS))

    # 1. validity indices for k-means and Ward
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, ind, better in zip(axes, ["silhouette", "calinski_harabasz", "davies_bouldin"],
                               ["higher", "higher", "lower"]):
        for meth, c in [("k-means", COLORS[0]), ("ward/euclidean", COLORS[1])]:
            v = validity[validity.method == meth]
            ax.plot(v.k, v[ind], "o-", color=c, label=meth)
        ax.axvline(K, color="grey", ls=":")
        ax.set(title=f"{ind.replace('_', '-')} ({better} = better)", xlabel="k")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "cluster_validity.png"); plt.close(fig)

    # 2. cluster trajectories
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, v, t in zip(axes, ["debtors_per_1000", "garnished_share", "debt_per_debtor_k"],
                        ["Debtors per 1,000 adults*", "Share with wage garnishment", "Debt per debtor, kSEK (median)"]):
        for c in order:
            s = p[p.cluster == c].groupby("year")[v].median()
            ax.plot(s.index, s.values, color=col[c], lw=2, label=c)
        ax.set(title=t, xticks=[2010, 2015, 2020, 2025])
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, "*Using 2025 adult population as denominator for all years.", fontsize=7, color="grey")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIG / "cluster_trajectories.png"); plt.close(fig)

    # 3. national debtors vs macro
    nat = p.groupby("year")["debtors"].sum() / 1000
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(nat.index, nat.values, color=COLORS[0], lw=2.2, label="People in debt at Kronofogden (000s, adults)")
    ax.set_ylabel("thousands")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    yrs = sorted(D.POLICY_RATE)
    ax2.plot(yrs, [(D.POLICY_RATE.get(y - 1, np.nan) + D.POLICY_RATE.get(y - 2, np.nan)) / 2 for y in yrs],
             color=COLORS[1], label="Policy rate in force, 2-yr avg, %")
    ax2.plot(yrs, [D.UNEMPLOYMENT[y] for y in yrs], color=COLORS[2], ls="--", label="Unemployment, %")
    ax2.set_ylabel("%")
    h = ax.get_legend_handles_labels(); h2 = ax2.get_legend_handles_labels()
    ax.legend(h[0] + h2[0], h[1] + h2[1], frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Debt problems follow interest rates, not unemployment")
    fig.tight_layout(); fig.savefig(FIG / "national_debtors_vs_macro.png"); plt.close(fig)

    # 4. per-cluster rate sensitivity
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, c in enumerate(order):
        b, se = coef_cl.loc[f"policy_rate:{c}", "coef"], coef_cl.loc[f"policy_rate:{c}", "dk_se"]
        ax.errorbar(100 * b, i, xerr=196 * se, fmt="o", color=col[c], capsize=4)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set(yticks=range(3), yticklabels=order, xlabel="% change in debtors per +1 pp rate (95% Driscoll-Kraay CI)",
           title="Interest-rate sensitivity by cluster")
    fig.tight_layout(); fig.savefig(FIG / "rate_sensitivity_by_cluster.png"); plt.close(fig)

    # 5. stress scenario
    s = stress.loc[order]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(order, s["change_pct"], color=[col[c] for c in order],
            xerr=[s["change_pct"] - s["ci_lo_pct"], s["ci_hi_pct"] - s["change_pct"]], capsize=4)
    for i, c in enumerate(order):
        ax.text(s.loc[c, "ci_hi_pct"] + 0.3, i, f"+{s.loc[c, 'extra_debtors']:,.0f} people", va="center", fontsize=8)
    ax.set(xlabel="% change in people in debt vs 2025",
           title=f"Adverse scenario: rate +{RATE_SHOCK_PP:.0f} pp for two years (as 2022-23)")
    ax.set_xlim(0, s["ci_hi_pct"].max() * 1.45)
    fig.tight_layout(); fig.savefig(FIG / "stress_scenario.png"); plt.close(fig)

    # 6. back-test of national fit
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(backtest.index, backtest.actual / 1000, "o-", color=COLORS[0], label="Actual")
    ax.plot(backtest.index, backtest.fitted / 1000, "s--", color=COLORS[1], label="Model (FE: rate in force + trend)")
    ax.set(ylabel="People in debt, thousands", title="In-sample fit, summed over 290 municipalities")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "national_fit.png"); plt.close(fig)


def debt_amount_figure() -> pd.DataFrame:
    """Total debt at Kronofogden by creditor type, with the policy rate."""
    a = D.load_debt_amounts()
    a.round(2).to_csv(OUT / "debt_amounts_national.csv")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.stackplot(a.index, a["private_creditors_E"], a["public_creditors_A"], colors=[COLORS[0], COLORS[1]],
                 alpha=0.85, labels=["Private creditors (banks, credit firms, landlords)",
                                     "Public creditors (taxes, fees, fines)"])
    ax.set(ylabel="Billion SEK (nominal)", xlim=(2010, 2025),
           title="Debt owed at Kronofogden more than doubled, 2010-2025")
    ax.axvspan(2022, 2025, color="grey", alpha=0.12)
    ax.text(2023.5, 8, "rate shock", fontsize=9, color="white", ha="center", fontweight="bold")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot(sorted(D.POLICY_RATE), [D.POLICY_RATE[y] for y in sorted(D.POLICY_RATE)], color="black",
             lw=1.5, ls="--", label="Policy rate, % (right)")
    ax2.set_ylabel("%")
    h, l = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h + h2, l + l2, frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "debt_amounts_by_creditor.png"); plt.close(fig)
    return a


if __name__ == "__main__":
    main()
