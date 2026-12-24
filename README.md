# Household debt stress in Swedish municipalities, 2010–2025

**Which parts of Sweden are most exposed to an interest-rate shock?**
A panel of all **290 municipalities × 16 years** of Kronofogden (Swedish Enforcement Authority) debt data, analysed with the methods from my PhD in statistics: multivariate panel clustering, panel unit-root tests, a fixed-effects model with Driscoll–Kraay standard errors, and panel diagnostics. A simple macro **stress scenario** at the end does what a bank's stress-testing "satellite model" does.

## Key findings

![Debt amounts](reports/figures/debt_amounts_by_creditor.png)

0. **The money picture first.** Debt owed by private persons at Kronofogden grew from 65 billion SEK in 2010 to 154 billion in 2025 (nominal). The pace changed sharply with the rate shock:
   - **2010–2021:** about 3.4% a year.
   - **2021–2025:** about 13% a year.
   - Debts to public creditors (taxes, fees, fines) more than doubled from 2021 to 2025 (+107%).
   - Debts to private creditors (banks, credit companies, landlords) rose 52%.

   Part of the rise is inflation, since the 2022–23 CPI jump was itself the reason for the rate hikes, but the break in trend is far larger than inflation alone.

1. **Debt problems follow interest rates, not unemployment.** Each +1 percentage point in the policy rate (two-year average in force) raises the number of people in debt at Kronofogden by **2.7%** (Driscoll–Kraay p < 0.001). Unemployment has no robust effect: it is insignificant in first differences and has the wrong sign in levels, because unemployment jumped in 2020–21 while COVID support kept debts falling.
2. **Three types of municipality.** Clustering their 16-year trajectories (debtors per 1,000 adults, share under wage garnishment, debt per debtor) gives:

   | Cluster | Municipalities | Examples | Debtors per 1,000 adults (2025, median) | Debt per debtor (median) |
   |---|---|---|---|---|
   | **Low stress** | 68 | Stockholm, Göteborg, Malmö, Uppsala, Lund, Nacka, Danderyd | 30 | 394 kSEK |
   | **Medium stress** | 140 | Umeå, Kiruna; much of Norrland, Småland and Dalarna | 41 | 302 kSEK |
   | **High stress** | 82 | Filipstad, Ljusnarsberg, Södertälje, Botkyrka; parts of Värmland and Skåne | 58 | 297 kSEK |

3. **The surprise: the *lowest*-stress areas are the *most* rate-sensitive.** Low-stress municipalities are about 1.7–1.9 times as sensitive to rates as high-stress municipalities, depending on the model (main model: +4.0% vs +2.1% per pp; difference 0.018, DK SE 0.004, p < 0.001). One possible explanation is that debts are larger there and more tied to housing, but this data can't test that.

4. **Stress scenario: a repeat of 2022–23** (rate +4 pp for two years) adds about **44,000 people** in debt nationally (+12.9%). **58%** of them (25,600) would be in the "Low stress" metropolitan cluster.

| | |
|---|---|
| ![Macro](reports/figures/national_debtors_vs_macro.png) | ![Stress](reports/figures/stress_scenario.png) |
| ![Trajectories](reports/figures/cluster_trajectories.png) | ![Sensitivity](reports/figures/rate_sensitivity_by_cluster.png) |

**Why this matters for credit risk:** the result is a segment-level sensitivity, exactly what IFRS 9 forward-looking adjustments and bank stress tests need. A portfolio concentrated in "safe" metropolitan areas is *more* exposed to a rate shock than its average risk level suggests.

---

## Method: the same steps as my PhD

| Step | PhD (67 countries, CO₂ / GDP / renewables, 1975–2017) | This project (290 municipalities, debt, 2010–2025) |
|---|---|---|
| 1. Clustering | Multivariate panel clustering; hierarchical (several linkages and distances) and k-means; k chosen by silhouette, Dunn, Calinski–Harabasz and cophenetic correlation | Same. Each municipality's 3 variables × 16 years are standardised per year and capped at ±3 SD. k = 3 is chosen with k-means, which has the best Davies–Bouldin among balanced solutions, the highest CH, and silhouette 0.21. Agreement with Ward clustering: ARI 0.41. |
| 2. Outliers | China and India, the US and Luxembourg formed their own groups | Two kinds: a few huge debts inflating averages (Vadstena, Lidingö, Danderyd, Östhammar) and real structural debt (Ljusnarsberg, Perstorp). Handled with log debt and capping at ±3 SD; removing all 9 outliers changes almost nothing (see Limitations). |
| 3. Unit roots | ADF: all series I(1) | Fisher (Maddala–Wu) panel ADF. log debtors: unit root not rejected (p = 1.0). First differences: stationary (p < 0.001). |
| 4. Model choice | Breusch–Pagan LM → panel; Hausman → FE | BP LM rejects pooled OLS (p < 0.001). Hausman isn't informative here: with only national drivers in a balanced panel, FE and RE slopes are identical. FE is used. |
| 5. Diagnostics | Pesaran CD, Wooldridge, modified Wald all rejected | All three reject: cross-sectional dependence (CD = 112, mean \|ρ\| = 0.41), serial correlation, heteroskedasticity |
| 6. Estimation | FE with Driscoll–Kraay SEs | FE with Driscoll–Kraay SEs. DK SEs are about 3× the naive ones (0.0034 vs 0.0011 for the rate), so naive inference would badly overstate precision. |
| 7. Long run | Johansen / Engle–Granger cointegration | Residuals of the levels model are stationary (Fisher-ADF p < 0.001), consistent with cointegration. The first-difference model gives the same rate effect (+2.7% per pp, p < 0.001). |
| 8. New | none | Cluster-specific slopes, a Wald test that they are equal, and a stress scenario with 95% DK intervals |


**Final model:**

```math
\ln(\text{debtors}_{it}) = \alpha_i + \beta_{c(i)}\,\bar{r}_t + \gamma\,t + \varepsilon_{it}
```

- $\alpha_i$ is a municipality fixed effect.
- $\overline{r}_{t}$ is the average Riksbank policy rate in force in years $t$ and $t-1$.
- $\beta_{c(i)}$ is the rate slope for municipality $i$'s cluster.
- $t$ is a linear trend (−1.2% per year, picking up the long-run decline in debtors from 2010 to 2021).

The two-year average was chosen over the current-year rate because it fits better (within R² 0.37 vs 0.33, and a 2025 error of −4.8% vs −7.8%). Unpaid bills take months to a year to reach Kronofogden.

**Fit:** summed over all municipalities, the model reproduces the national series with a mean absolute error of 2.2% (2012–2025). See `reports/figures/national_fit.png`.

## Limitations, stated as a validator would

- **Macro drivers are national only.** Unemployment and the rate vary only over time (14 usable years), so identification rests on the time dimension. The next step is municipal unemployment from Arbetsförmedlingen.
- **One rate shock.** The difference between clusters holds with separate trends per cluster (+3.5% vs +2.0%) and in first differences (+3.6% vs +1.9%). With data up to 2021 only, it disappears (p = 0.71) and the rate effect turns negative. The result therefore rests on 2022–2025, when inflation was also high: it is an association, not proof of cause.
- **Population denominator.** Debtors per 1,000 adults uses each municipality's 2025 adult population for every year, which is used only for clustering. The model uses log counts with fixed effects, so population levels drop out, but population *growth* partly ends up in the trend.
- **The trend is assumed constant** in the scenario. The 2016 debt-restructuring reform and other policy changes are not modelled separately.
- **Low power.** With T = 16, individual ADF tests have little power. The panel versions help but don't remove the problem.
- **The clustering structure is moderate** (silhouette 0.21). Municipalities lie on a continuum, and the clusters are a useful segmentation, not natural groups.
  - **Outlier check** (`robustness_outliers.py`): 9 municipalities have at least 8 of their 48 values beyond ±3 SD: Ljusnarsberg, Perstorp, Sorsele, Tjörn, Danderyd, Essunga, Lidingö, Vadstena and Östhammar.
  - Removing them does **not** raise the silhouette (k-means at k = 3: 0.200 against 0.209), so outliers are not why the structure is weak.
  - The clusters barely change: only 5 of 281 municipalities switch, and the agreement between the two clusterings (ARI) is 0.94.
  - The rate slopes are stable: metro +4.2% per pp against +4.0%, high-stress +2.2% against +2.1%.
- **The 2025 level is underpredicted by about 5%.** Debts are more persistent than the model assumes, which matches the serial correlation found in the diagnostics. A dynamic panel model (for example Arellano–Bond) would be the next refinement.
- **Kronofogden debtors are not loan defaults.** They include unpaid taxes, fines and consumer debts. They are a proxy for household payment stress, not a bank's PD.

## Data

- **Kronofogden**, *Skuldsättning privatpersoner 2010–2025*: people in debt, debt amount and wage garnishment by municipality, year, age and sex (`data/raw/`). Download it from kronofogden.se → Statistik.
- **Kronofogden**, *Utveckling av skuldbeloppet 2010–2025*: national debt owed at year end, split into public creditors (A-mål) and private creditors (E-mål).
- **SCB**, Labour Force Surveys: annual unemployment rate, ages 15–74.
- **Riksbank**: policy (repo) rate decisions.

## Step-by-step notebook

[`notebooks/sweden_debt_panel_analysis.ipynb`](notebooks/sweden_debt_panel_analysis.ipynb) rebuilds the whole analysis in 10 explained steps, from the data check to the robustness test, with all outputs saved. It reads the analysis-ready panel `data/sweden_debt_panel_2010_2025.csv`.

## Run it

```bash
pip install -r requirements.txt
python run_analysis.py        # about 10 s; writes reports/ and figures
```

```
├── run_analysis.py      # full pipeline: clusters → unit roots → FE + DK → diagnostics → stress
├── notebooks/           # step-by-step notebook with outputs
├── robustness_outliers.py  # outlier check: remove 9 outliers, redo clusters and model
├── robustness_trends.py    # separate trends, first differences, data to 2021 only
├── src/data.py          # panel construction, macro series
├── src/methods.py       # clustering validity, Fisher-ADF, Pesaran CD, Wooldridge, modified Wald, Hausman, BP LM
└── reports/             # CSV results, results.json, figures
```

*Esra Ugurca, PhD (Statistics, Ankara University, 2023). PhD thesis: "Multivariable Statistical Modelling on Panel Data".*
