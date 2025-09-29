#!/usr/bin/env python3
# pages/6_Human_Summary.py — Hard-coded human summaries for key housing tables
# Restricts access to a whitelist of human-facing tables (no doc_*), and produces clear narratives.

import sqlite3
from pathlib import Path
from typing import Tuple, Optional, List

import numpy as np
import pandas as pd
import streamlit as st

from components.ui_theme import apply_theme, topbar, sidebar_brand
# from components.ui_theme_plus import apply_theme, topbar, sidebar_brand


apply_theme()
sidebar_brand()  # optional
topbar(title="HomeLens", subtitle="Housing Analytics", badges=["Local-first","Free"])




# st.set_page_config(page_title="Human Summary", page_icon="🧠", layout="wide")

# -----------------------------
# Read the active DB from Home.py
# -----------------------------
ACTIVE_DB = st.session_state.get("active_db_path", r"C:\Users\falak\Downloads\ALL_trail\6-09-2025\App\Backend\Data_for_db2\central_housing.db")
if not ACTIVE_DB or not Path(ACTIVE_DB).exists():
    st.error("No active database selected. Go to **Home** and pick a database in the sidebar.")
    st.stop()

# -----------------------------
# Whitelist of allowed tables (only)
# -----------------------------
WHITELIST: List[str] = [
    "age_of_first_time_buyers_data",
    "fuel_poverty", "fuel_poverty_data",
    "home_ownership_data",
    "income_spent_on_rent_data", "spending_on_rent_data",
    "overcrowded_households_data",
    "housing_with_damp_problems_data",
    "people_living_in_non_decent_homes_data",
    "new_social_housing_lettings_data",
    "renting_from_a_private_landlord_data",
    "renting_social_housing_data",
    "households_under_occupying_their_homes_data",
    "vulnerable_households_data",
    "length_of_tenancy_data",
    "time_spent_living_in_current_home_data",
]

# -----------------------------
# Helpers
# -----------------------------
def load_table(db: str, table: str) -> pd.DataFrame:
    with sqlite3.connect(db) as conn:
        return pd.read_sql_query(f'SELECT * FROM "{table}"', conn)

def to_num(s: pd.Series) -> pd.Series:
    """Robust numeric coercion for mixed 'value' columns (e.g., '23.1%', '1,234')."""
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False), errors="coerce")

def safe_year_col(df: pd.DataFrame) -> str:
    for cand in ("time", "Time", "year", "Year"):
        if cand in df.columns:
            return cand
    # fallback: create one
    df["time"] = None
    return "time"

def safe_ethnicity_col(df: pd.DataFrame) -> Optional[str]:
    for cand in ("ethnicity", "Ethnicity"):
        if cand in df.columns:
            return cand
    return None

def pick_best_measure(df: pd.DataFrame, prefer_keywords: Optional[List[str]] = None) -> pd.DataFrame:
    """Choose the most complete/meaningful measure slice."""
    if "measure" not in df.columns or df["measure"].isna().all():
        return df
    d = df.copy()
    d["value_num"] = to_num(d.get("value", pd.Series(dtype=float)))
    if prefer_keywords:
        mask = d["measure"].astype(str).str.lower().str.contains("|".join(prefer_keywords))
        if mask.any():
            return d[mask].copy()
    # else pick measure with most numeric values present
    counts = d.groupby("measure")["value_num"].apply(lambda s: s.notna().sum()).sort_values(ascending=False)
    if not counts.empty:
        return d[d["measure"] == counts.index[0]].copy()
    return d

def latest_year_str(df: pd.DataFrame, yr: str) -> Optional[str]:
    yrs = pd.to_numeric(df[yr].astype(str), errors="coerce")
    if yrs.notna().any():
        return str(int(yrs.max()))
    return None

def top_by_year_and_ethnicity(df: pd.DataFrame, yr: str, eth: str, how="mean") -> pd.DataFrame:
    d = df.dropna(subset=[yr, eth, "value_num"])
    if d.empty:
        return pd.DataFrame(columns=[yr, eth, "value_num"])
    grp = getattr(d.groupby([yr, eth], dropna=False)["value_num"], how)().reset_index()
    return grp

def fmt_val(x: float, assume_percent: bool = False) -> str:
    try:
        f = float(x)
    except:
        return str(x)
    if assume_percent:
        return f"{f:.1f}%"
    if abs(f) >= 1_000_000:
        return f"{f/1_000_000:.2f}M"
    if abs(f) >= 1_000:
        return f"{f:,.0f}"
    return f"{f:,.3f}"

# -----------------------------
# Table-specific summaries
# -----------------------------
def summarize_age_of_first_time_buyers(df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
    yr = safe_year_col(df)
    eth = safe_ethnicity_col(df)
    if eth is None or "value" not in df.columns:
        return ("I couldn't find standard columns to summarise this table.", pd.DataFrame())

    d = pick_best_measure(df, prefer_keywords=["first", "buyer", "buyers"])
    d["value_num"] = to_num(d["value"])
    grp = top_by_year_and_ethnicity(d, yr, eth, how="sum")
    if grp.empty:
        return ("No numeric values available to summarise.", pd.DataFrame())

    best = grp.loc[grp["value_num"].idxmax()]
    best_year, best_eth, best_val = str(best[yr]), str(best[eth]), best["value_num"]
    latest = latest_year_str(grp, yr) or best_year
    latest_top = grp[grp[yr].astype(str) == latest].sort_values("value_num", ascending=False).head(5)

    narrative = (
        f"**Age of First-Time Buyers — Ethnicity**\n\n"
        f"- Highest observed value: **{best_eth}** in **{best_year}** "
        f"with **{fmt_val(best_val)}** (measure slice chosen by completeness).\n"
    )
    if not latest_top.empty:
        tops = "; ".join([f"{r[eth]} ({fmt_val(r['value_num'])})" for _, r in latest_top.iterrows()])
        narrative += f"- In the **latest year {latest}**, leaders were: {tops}.\n"
    return narrative, grp.sort_values([yr, "value_num"], ascending=[True, False])

def summarize_fuel_poverty(df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
    rename = {c: c.strip().lower() for c in df.columns}
    d = df.rename(columns=rename).copy()
    yr = safe_year_col(d); eth = safe_ethnicity_col(d)
    if eth is None or "value" not in d.columns:
        return ("I couldn't find standard columns to summarise this table.", pd.DataFrame())
    d["value_num"] = to_num(d["value"])
    grp = top_by_year_and_ethnicity(d, yr, eth, how="mean")
    if grp.empty:
        return ("No numeric values available to summarise.", pd.DataFrame())

    best = grp.loc[grp["value_num"].idxmax()]
    best_year, best_eth, best_val = str(best[yr]), str(best[eth]), best["value_num"]
    latest = latest_year_str(grp, yr) or best_year
    latest_top = grp[grp[yr].astype(str) == latest].sort_values("value_num", ascending=False).head(5)

    narrative = (
        f"**Fuel Poverty — Ethnicity**\n\n"
        f"- Highest recorded rate: **{best_eth}** in **{best_year}** at **{fmt_val(best_val, True)}**.\n"
    )
    if not latest_top.empty:
        tops = "; ".join([f"{r[eth]} ({fmt_val(r['value_num'], True)})" for _, r in latest_top.iterrows()])
        narrative += f"- In the **latest year {latest}**, most affected groups: {tops}.\n"
    return narrative, grp.sort_values([yr, "value_num"], ascending=[True, False])

def summarize_home_ownership(df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
    yr = safe_year_col(df); eth = safe_ethnicity_col(df)
    if eth is None:
        return ("I couldn't find standard columns to summarise this table.", pd.DataFrame())
    d = pick_best_measure(df, prefer_keywords=["owner", "owned", "owner-occupied"])
    value_col = "value" if "value" in d.columns else None
    if not value_col:
        return ("No numeric value column found to summarise home ownership.", pd.DataFrame())
    d["value_num"] = to_num(d[value_col])
    grp = top_by_year_and_ethnicity(d, yr, eth, how="mean")
    if grp.empty:
        return ("No numeric values available to summarise.", pd.DataFrame())

    best = grp.loc[grp["value_num"].idxmax()]
    best_year, best_eth, best_val = str(best[yr]), str(best[eth]), best["value_num"]
    latest = latest_year_str(grp, yr) or best_year
    latest_top = grp[grp[yr].astype(str) == latest].sort_values("value_num", ascending=False).head(5)

    narrative = (
        f"**Home Ownership — Ethnicity**\n\n"
        f"- Highest ownership: **{best_eth}** in **{best_year}**, at **{fmt_val(best_val, True)}**.\n"
    )
    if not latest_top.empty:
        tops = "; ".join([f"{r[eth]} ({fmt_val(r['value_num'], True)})" for _, r in latest_top.iterrows()])
        narrative += f"- In **{latest}**, groups with the highest ownership: {tops}.\n"
    return narrative, grp.sort_values([yr, "value_num"], ascending=[True, False])

def summarize_percent_like(df: pd.DataFrame, title: str) -> Tuple[str, pd.DataFrame]:
    """Generic % summary: highest ethnicity/year + latest year top 5."""
    yr = safe_year_col(df); eth = safe_ethnicity_col(df)
    if eth is None or "value" not in df.columns:
        return (f"I couldn't find standard columns to summarise **{title}**.", pd.DataFrame())
    d = df.copy()
    d["value_num"] = to_num(d["value"])
    grp = top_by_year_and_ethnicity(d, yr, eth, how="mean")
    if grp.empty:
        return ("No numeric values available to summarise.", pd.DataFrame())
    best = grp.loc[grp["value_num"].idxmax()]
    best_year, best_eth, best_val = str(best[yr]), str(best[eth]), best["value_num"]
    latest = latest_year_str(grp, yr) or best_year
    latest_top = grp[grp[yr].astype(str) == latest].sort_values("value_num", ascending=False).head(5)

    narrative = (
        f"**{title} — Ethnicity**\n\n"
        f"- Highest rate: **{best_eth}** in **{best_year}**, **{fmt_val(best_val, True)}**.\n"
    )
    if not latest_top.empty:
        tops = "; ".join([f"{r[eth]} ({fmt_val(r['value_num'], True)})" for _, r in latest_top.iterrows()])
        narrative += f"- Latest year **{latest}**: {tops}.\n"
    return narrative, grp.sort_values([yr, "value_num"], ascending=[True, False])

def summarize_count_like(df: pd.DataFrame, title: str, prefer_keywords=None) -> Tuple[str, pd.DataFrame]:
    """Generic count summary: sum values and report top ethnicity/year."""
    yr = safe_year_col(df); eth = safe_ethnicity_col(df)
    if eth is None or "value" not in df.columns:
        return (f"I couldn't find standard columns to summarise **{title}**.", pd.DataFrame())
    d = pick_best_measure(df, prefer_keywords=prefer_keywords or [])
    d["value_num"] = to_num(d["value"])
    grp = top_by_year_and_ethnicity(d, yr, eth, how="sum")
    if grp.empty:
        return ("No numeric values available to summarise.", pd.DataFrame())
    best = grp.loc[grp["value_num"].idxmax()]
    best_year, best_eth, best_val = str(best[yr]), str(best[eth]), best["value_num"]
    latest = latest_year_str(grp, yr) or best_year
    latest_top = grp[grp[yr].astype(str) == latest].sort_values("value_num", ascending=False).head(5)

    narrative = (
        f"**{title} — Ethnicity**\n\n"
        f"- Highest observed total: **{best_eth}** in **{best_year}** with **{fmt_val(best_val)}**.\n"
    )
    if not latest_top.empty:
        tops = "; ".join([f"{r[eth]} ({fmt_val(r['value_num'])})" for _, r in latest_top.iterrows()])
        narrative += f"- Latest year **{latest}** leaders: {tops}.\n"
    return narrative, grp.sort_values([yr, "value_num"], ascending=[True, False])

# Table dispatchers (hard-coded)
def summarize_income_spent_on_rent(df):         # typically % of income
    return summarize_percent_like(df, "Income Spent on Rent")

def summarize_spending_on_rent(df):             # may also be %; if currency, the narrative still reads well
    return summarize_percent_like(df, "Spending on Rent")

def summarize_overcrowded(df):
    return summarize_percent_like(df, "Overcrowded Households")

def summarize_damp(df):
    return summarize_percent_like(df, "Homes with Damp Problems")

def summarize_non_decent(df):
    return summarize_percent_like(df, "People in Non-decent Homes")

def summarize_private_renting(df):
    return summarize_percent_like(df, "Renting from a Private Landlord")

def summarize_social_renting(df):
    return summarize_percent_like(df, "Renting Social Housing")

def summarize_under_occupying(df):
    return summarize_percent_like(df, "Households Under-occupying Their Homes")

def summarize_new_lettings(df):                 # often counts or shares; we’ll sum counts
    return summarize_count_like(df, "New Social Housing Lettings", prefer_keywords=["lettings","new","allocations"])

def summarize_vulnerable_households(df):        # has 'reasonable_preference'; use % narrative
    # If a column 'reasonable_preference' exists, summarise across it but still report by ethnicity
    return summarize_percent_like(df, "Vulnerable Households")

def summarize_length_of_tenancy(df):
    # If the table encodes categories (e.g., '1–2 years'), we still take the % by ethnicity/year and report top groups.
    # If a numeric 'value' is the average, works as well.
    return summarize_percent_like(df, "Length of Tenancy (share/level)")

def summarize_time_in_current_home(df):
    return summarize_percent_like(df, "Time Spent Living in Current Home")

# Dispatcher map
SUMMARIZERS = {
    "age_of_first_time_buyers_data": summarize_age_of_first_time_buyers,
    "fuel_poverty": summarize_fuel_poverty,
    "fuel_poverty_data": summarize_fuel_poverty,
    "home_ownership_data": summarize_home_ownership,
    "income_spent_on_rent_data": summarize_income_spent_on_rent,
    "spending_on_rent_data": summarize_spending_on_rent,
    "overcrowded_households_data": summarize_overcrowded,
    "housing_with_damp_problems_data": summarize_damp,
    "people_living_in_non_decent_homes_data": summarize_non_decent,
    "new_social_housing_lettings_data": summarize_new_lettings,
    "renting_from_a_private_landlord_data": summarize_private_renting,
    "renting_social_housing_data": summarize_social_renting,
    "households_under_occupying_their_homes_data": summarize_under_occupying,
    "vulnerable_households_data": summarize_vulnerable_households,
    "length_of_tenancy_data": summarize_length_of_tenancy,
    "time_spent_living_in_current_home_data": summarize_time_in_current_home,
}

# -----------------------------
# UI
# -----------------------------
st.title("Homelens: Summarized Data")
st.caption("Only Summarized datasets are available here. Document/index tables are intentionally hidden.")

tbl = st.selectbox("Choose a dataset", options=WHITELIST, index=0,
                   help="Only the whitelisted datasets are available here.")
print('Active db', ACTIVE_DB)
df = load_table(ACTIVE_DB, tbl)

summarizer = SUMMARIZERS.get(tbl)
if summarizer is None:
    st.error("No summariser configured for this table.")
    st.stop()

with st.spinner("Computing insights…"):
    summary_text, support_df = summarizer(df)

st.subheader("Summarized Narrative insight")
st.markdown(summary_text)

st.subheader("Supporting view")
if support_df is not None and not support_df.empty:
    st.dataframe(support_df.head(200), use_container_width=True)
else:
    st.caption("No supporting table to show.")

with st.expander("See a small sample of the raw table (first 50 rows)"):
    st.dataframe(df.head(50), use_container_width=True)

st.caption("Access restricted to human-facing datasets. Doc/index tables are disabled on this page.")
