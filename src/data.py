"""Build the municipality x year panel from Kronofogden's export and add
national macro drivers (SCB unemployment, Riksbank policy rate)."""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW = "data/raw/kronofogden_skuldsattning_2010_2025.xlsx"

# SCB, Labour Force Surveys (AKU): unemployment rate 15-74 years, annual, %.
# https://scb.se/hitta-statistik/sverige-i-siffror/samhallets-ekonomi/arbetsloshet-i-sverige/
UNEMPLOYMENT = {2010: 8.7, 2011: 7.9, 2012: 8.1, 2013: 8.1, 2014: 8.0, 2015: 7.5, 2016: 7.1,
                2017: 6.8, 2018: 6.5, 2019: 6.9, 2020: 8.5, 2021: 8.9, 2022: 7.5, 2023: 7.7,
                2024: 8.4, 2025: 8.8}

# Riksbank policy (repo) rate as decided by year end, %.
# https://www.riksbank.se/en-gb/statistics/search-interest--exchange-rates/
POLICY_RATE = {2010: 1.25, 2011: 1.75, 2012: 1.00, 2013: 0.75, 2014: 0.00, 2015: -0.35,
               2016: -0.50, 2017: -0.50, 2018: -0.25, 2019: 0.00, 2020: 0.00, 2021: 0.00,
               2022: 2.50, 2023: 4.00, 2024: 2.50, 2025: 1.75}


def load_panel(path: str = RAW) -> pd.DataFrame:
    """One row per municipality and year, adults (18+) only."""
    d = pd.read_excel(path, sheet_name="data").iloc[:, :8]
    d.columns = ["county", "municipality", "year", "age", "sex", "debtors", "debt", "garnished"]
    d = d[(d["age"] != "0-17 år") & (d["municipality"] != "ÖVRIGT")]
    p = (d.groupby(["county", "municipality", "year"], as_index=False)[["debtors", "debt", "garnished"]]
         .sum())

    # Adult population is not in the export, but Kronofogden's share sheet gives
    # debtors / population 18+ for 2025, so population = debtors / share.
    s = pd.read_excel(path, sheet_name="Andel Skuldsatta", header=None).iloc[10:, [1, 10]]
    s.columns = ["municipality", "share_2025"]
    s = s.dropna()
    s["municipality"] = s["municipality"].astype(str).str.strip().str.upper()
    p = p.merge(s, on="municipality", how="left")
    d25 = p[p["year"] == 2025].set_index("municipality")["debtors"]
    p["share_2025"] = p["share_2025"].astype(float)
    p["pop_2025"] = p["municipality"].map(d25) / p["share_2025"]

    p["debtors_per_1000"] = 1000 * p["debtors"] / p["pop_2025"]
    p["log_debtors"] = np.log(p["debtors"])
    p["garnished_share"] = p["garnished"] / p["debtors"]
    p["debt_per_debtor_k"] = p["debt"] / p["debtors"] / 1000
    p["log_debt_per_debtor"] = np.log(p["debt_per_debtor_k"])
    p["unemployment"] = p["year"].map(UNEMPLOYMENT)
    p["policy_rate"] = p["year"].map(POLICY_RATE)
    return p.sort_values(["municipality", "year"]).reset_index(drop=True)


def load_debt_amounts(path: str = "data/raw/kronofogden_skuldbelopp_2010_2025.xlsx") -> pd.DataFrame:
    """National debt owed by private persons at Kronofogden at year end, billion SEK.
    A-mål: public creditors (taxes, fees, fines). E-mål: private creditors
    (banks, credit companies, landlords, telecoms)."""
    raw = pd.read_excel(path, header=None)
    years = raw.iloc[4, 1:].astype(int).to_numpy()
    out = pd.DataFrame({"public_creditors_A": raw.iloc[5, 1:].astype(float).to_numpy(),
                        "private_creditors_E": raw.iloc[6, 1:].astype(float).to_numpy(),
                        "total": raw.iloc[7, 1:].astype(float).to_numpy()}, index=years) / 1e9
    out.index.name = "year"
    return out
