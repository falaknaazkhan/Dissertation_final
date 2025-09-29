#!/usr/bin/env python3
# Streamlit Data Explorer for homelens.db-like databases
# Run: streamlit run data_explorer_app.py

import os, glob, sqlite3
import pandas as pd
import streamlit as st
from io import BytesIO
from typing import Dict, List, Tuple
from components.ui_theme import apply_theme, topbar, sidebar_brand
# from components.ui_theme_plus import apply_theme, topbar, sidebar_brand

apply_theme()
sidebar_brand()  # optional
topbar(title="HomeLens", subtitle="Housing Analytics", badges=["Local-first","Free"])

# st.set_page_config(page_title="Homelens Data Explorer", page_icon="🏠", layout="wide")

# -------------------------------
# Scan for databases (single select)
# -------------------------------
def find_databases(search_roots: List[str]) -> List[str]:
    pats = ("*.db", "*.sqlite", "*.sqlite3")
    found = []
    for root in search_roots:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            continue
        for pat in pats:
            found += glob.glob(os.path.join(root, pat))
    return sorted(set(found), key=lambda p: (os.path.basename(p).lower(), p.lower()))

DEFAULT_SEARCH_DIRS = [
    ".", "./data", "./db", os.path.expanduser("~")
]

# -------------------------------
# Caching helpers
# -------------------------------
@st.cache_resource
def get_conn(db_path: str):
    return sqlite3.connect(db_path, check_same_thread=False)

@st.cache_data
def list_tables_and_views(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("""
            SELECT name, type
            FROM sqlite_master
            WHERE type IN ('table','view')
            ORDER BY type DESC, name
        """, conn)

@st.cache_data
def get_columns(db_path: str, table: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(f"PRAGMA table_info('{table}')", conn)
        # df columns: cid, name, type, notnull, dflt_value, pk
        return df

@st.cache_data
def sample_values(db_path: str, table: str, column: str, n: int = 3) -> List[str]:
    with sqlite3.connect(db_path) as conn:
        try:
            s = pd.read_sql_query(
                f'SELECT "{column}" AS v FROM "{table}" WHERE "{column}" IS NOT NULL LIMIT {n}',
                conn
            )["v"].astype(str).tolist()
            return s
        except Exception:
            return []

# -------------------------------
# Smart column descriptions
# -------------------------------
COLUMN_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    # Core tables
    "Locations": {
        "id": "Internal key for Locations (join target for fact tables via location_id).",
        "geo_level": "Granularity of this row: 'ward', 'town', or 'subconstituency'.",
        "la_code": "ONS Local Authority code (e.g., E07000177).",
        "la_name": "Local Authority name.",
        "ward_code": "ONS Ward code.",
        "ward_name": "Ward name.",
        "town_name": "Town name (used in Cherwell council tax XML).",
        "area_code": "Sub-constituency/MSOA code (E/W020...).",
        "area_name": "Sub-constituency/MSOA name."
    },
    "HousePrices": {
        "id": "Row id.",
        "location_id": "FK → Locations.id (ward rows).",
        "period": "Period label (e.g., 'Year ending Dec 2022').",
        "median_price": "Median price paid for residential property."
    },
    "CouncilTax": {
        "id": "Row id.",
        "location_id": "FK → Locations.id (town rows).",
        "band": "Council Tax band (A–H).",
        "charge": "Charge for the specified band.",
        "fiscal_year": "Fiscal year label (e.g., 2025-26)."
    },
    "Broadband": {
        "id": "Row id.",
        "location_id": "FK → Locations.id (sub-constituency/MSOA rows).",
        "superfast_availability": "Share with ≥30 Mbps available (fraction 0–1).",
        "gigabit_availability": "Share with gigabit available (fraction 0–1).",
        "below_uso": "Share below USO threshold (fraction 0–1).",
        "avg_download_speed_mbps": "Average download speed (Mbps).",
        "under_10mbps": "Share under 10 Mbps (fraction 0–1).",
        "over_30mbps": "Share over 30 Mbps (fraction 0–1)."
    },
    "Geo_Area_to_LAD": {
        "area_code": "MSOA/sub-constituency code.",
        "la_code": "Mapped Local Authority code.",
        "la_name": "Mapped Local Authority name."
    },
    "CouncilTaxLA": {
        "la_code": "Local Authority code (ONS).",
        "la_name": "Local Authority name.",
        "band_d": "Average Band D council tax (latest year).",
        "source": "Data origin/version."
    },
    # Views
    "vw_LA_HousePrices_Annual": {
        "la_code": "Local Authority code.",
        "la_name": "Local Authority name.",
        "year": "Calendar year (parsed from period).",
        "avg_median_price": "LA average of ward median prices for the year."
    },
    "vw_Broadband_LA": {
        "la_code": "Local Authority code.",
        "superfast": "Avg superfast availability across MSOAs (0–1).",
        "gigabit": "Avg gigabit availability across MSOAs (0–1).",
        "below_uso": "Avg share below USO (0–1).",
        "avg_speed": "Average download speed (Mbps).",
        "under_10": "Avg share under 10 Mbps (0–1).",
        "over_30": "Avg share over 30 Mbps (0–1)."
    },
    "vw_LA_MergedLatest": {
        "la_code": "Local Authority code.",
        "la_name": "Local Authority name.",
        "year": "Latest available year for LA.",
        "avg_median_price": "Latest LA avg median price.",
        "superfast": "Avg superfast availability across MSOAs (0–1).",
        "gigabit": "Avg gigabit availability across MSOAs (0–1).",
        "below_uso": "Avg share below USO (0–1).",
        "avg_speed": "Average download speed (Mbps).",
        "under_10": "Avg share under 10 Mbps (0–1).",
        "over_30": "Avg share over 30 Mbps (0–1).",
        "band_d": "Average Band D council tax (latest year)."
    }
}

def describe_column(table: str, col: str) -> str:
    return COLUMN_DESCRIPTIONS.get(table, {}).get(col, "")

# -------------------------------
# Join logic
# -------------------------------
def infer_join_keys(selected_tables: List[str], all_cols: Dict[str, List[str]]) -> Tuple[List[Tuple[str,str,str,str]], List[str]]:
    joins, extras = [], []
    has_locations = "Locations" in selected_tables

    for t in selected_tables:
        cols = all_cols.get(t, [])
        if "location_id" in cols:
            if not has_locations:
                extras.append("Locations")
                has_locations = True
            joins.append((t, "location_id", "Locations", "id"))

    if len(selected_tables) >= 2:
        for i in range(len(selected_tables)):
            for j in range(i+1, len(selected_tables)):
                t1, t2 = selected_tables[i], selected_tables[j]
                c1, c2 = set(all_cols.get(t1, [])), set(all_cols.get(t2, []))
                if "la_code" in c1 and "la_code" in c2:
                    joins.append((t1, "la_code", t2, "la_code"))
                elif "ward_code" in c1 and "ward_code" in c2:
                    joins.append((t1, "ward_code", t2, "ward_code"))
    uniq, seen = [], set()
    for j in joins:
        if j not in seen:
            uniq.append(j); seen.add(j)
    extras = [e for e in extras if e not in selected_tables]
    return uniq, extras

def try_build_query(tables: List[str], columns_per_table: Dict[str, List[str]], joins: List[Tuple[str,str,str,str]]) -> Tuple[str, List[str]]:
    issues = []
    if not tables:
        return "", ["No tables selected"]

    base = tables[0]
    select_cols = []
    for t in tables:
        cols = columns_per_table.get(t, [])
        for c in cols:
            select_cols.append(f'"{t}"."{c}" AS "{t}.{c}"')
    if not select_cols:
        return "", ["No columns selected"]

    sql = f'SELECT {", ".join(select_cols)}\nFROM "{base}"\n'
    added, remaining, used_pairs = {base}, [t for t in tables if t != base], set()

    progressed = True
    while remaining and progressed:
        progressed = False
        for t in list(remaining):
            candidates = [j for j in joins if (j[0]==t and j[2] in added) or (j[2]==t and j[0] in added)]
            if not candidates:
                continue
            jt = candidates[0]
            if jt[0] in added:
                left_table, left_col, right_table, right_col = jt
            else:
                left_table, left_col, right_table, right_col = jt[2], jt[3], jt[0], jt[1]
            key = (left_table, left_col, right_table, right_col)
            if key not in used_pairs:
                sql += f'LEFT JOIN "{right_table}" ON "{left_table}"."{left_col}" = "{right_table}"."{right_col}"\n'
                used_pairs.add(key)
            added.add(t)
            remaining.remove(t)
            progressed = True

    if remaining:
        issues.append("Some tables could not be joined automatically: " + ", ".join(remaining))
    return sql.strip(), issues

def download_df_buttons(df: pd.DataFrame, base_name: str):
    c1, c2 = st.columns(2)
    with c1:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download CSV", data=csv, file_name=f"{base_name}.csv", mime="text/csv")
    with c2:
        bio = BytesIO()
        # Using openpyxl by default (no extra install needed on many setups)
        with pd.ExcelWriter(bio, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="data")
        st.download_button(
            "⬇️ Download Excel",
            data=bio.getvalue(),
            file_name=f"{base_name}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

# -------------------------------
# UI
# -------------------------------
st.title("Homelens Data Explorer")
st.caption("Pick tables, choose columns, and download a CSV/XLSX. The app auto-joins on common keys; if not possible, export per-table.")
with st.sidebar:
    st.header("Select database")
    dbs = find_databases(DEFAULT_SEARCH_DIRS)
    if not dbs:
        st.error("No .db files found. Put a database in this folder (or ./data / ./db) and click Refresh.")
    display_names = [os.path.basename(p) for p in dbs]
    db_index = st.selectbox("Available databases", options=list(range(len(display_names))),
                            format_func=(lambda i: display_names[i] if dbs else "—"),
                            disabled=(len(dbs)==0))
    if st.button("🔄 Refresh"):
        st.rerun()

if not dbs:
    st.stop()

DB_PATH = dbs[db_index]
st.sidebar.success(f"Using: {os.path.basename(DB_PATH)}")
conn = get_conn(DB_PATH)

# Tables
tv = list_tables_and_views(DB_PATH)
tables = tv["name"].tolist()

with st.sidebar:
    st.header("Tables / Views")
    default_pick = ["vw_LA_MergedLatest"] if "vw_LA_MergedLatest" in tables else (tables[:1] if tables else [])
    selected = st.multiselect("Select one or more", options=tables, default=default_pick,
                              help="Facts (HousePrices, Broadband, CouncilTax) join via Locations.id; views with la_code join on la_code.")

# --- Smart Column Help panel ---
st.subheader("Choose columns")
help_search = st.text_input("Search within column descriptions (optional)", "")
help_tabs = st.tabs(["Select Columns", "ℹ️ Column Help"])

# Build column pickers + capture schema info for help panel
columns_per_table: Dict[str, List[str]] = {}
schema_rows = []  # (table, column, type, description, examples)

with help_tabs[0]:
    if not selected:
        st.info("Select at least one table/view from the sidebar.")
        st.stop()

    for t in selected:
        info = get_columns(DB_PATH, t)
        cols = info["name"].tolist()
        # capture schema for help panel
        for _, r in info.iterrows():
            col = r["name"]; ctype = (r["type"] or "").upper()
            desc = describe_column(t, col)
            examples = sample_values(DB_PATH, t, col, 3)
            schema_rows.append({
                "Table": t, "Column": col, "Type": ctype,
                "Description": desc, "Examples": ", ".join(examples)
            })

        with st.expander(f"Columns from **{t}**", expanded=True):
            default_cols = cols[: min(6, len(cols))]
            chosen = st.multiselect("Select columns", options=cols, default=default_cols, key=f"cols_{t}")
            # quick inline hints for the chosen columns
            if chosen:
                st.caption("Selected column notes:")
                for c in chosen:
                    d = describe_column(t, c)
                    if d:
                        st.markdown(f"- **{c}** — {d}")
            columns_per_table[t] = chosen

with help_tabs[1]:
    st.markdown("### Smart Column Help")
    help_df = pd.DataFrame(schema_rows)
    if help_search.strip():
        q = help_search.strip().lower()
        mask = (
            help_df["Table"].str.lower().str.contains(q) |
            help_df["Column"].str.lower().str.contains(q) |
            help_df["Type"].str.lower().str.contains(q) |
            help_df["Description"].str.lower().str.contains(q)
        )
        help_df = help_df[mask]
    st.dataframe(help_df.sort_values(["Table","Column"]), use_container_width=True, height=380)

# Infer joins (+ add Locations if needed), then RECOMPUTE joins
all_cols_simple = {t: get_columns(DB_PATH, t)["name"].tolist() for t in selected}
joins, extras = infer_join_keys(selected, all_cols_simple)
if extras:
    st.info("Supporting table(s) auto-added: " + ", ".join(extras))
    for e in extras:
        if e not in selected:
            selected.append(e)
            info = get_columns(DB_PATH, e)
            all_cols_simple[e] = info["name"].tolist()
            if e == "Locations" and "id" in all_cols_simple[e]:
                columns_per_table.setdefault(e, ["id"])
            else:
                columns_per_table.setdefault(e, all_cols_simple[e][:3])
    joins, _ = infer_join_keys(selected, all_cols_simple)

st.subheader("Preview & Export")
sql, issues = try_build_query(selected, columns_per_table, joins)

if sql:
    st.code(sql, language="sql")
    limit = st.slider("Row limit for preview", 100, 20000, 2000, step=100)
    q = sql + f"\nLIMIT {limit}"
    try:
        df = pd.read_sql_query(q, conn)
        st.dataframe(df, use_container_width=True, height=380)
        download_df_buttons(df, base_name="homelens_joined_export")
    except Exception as e:
        st.error(f"Joined query failed: {e}")

# Per-table fallback
if issues or (not sql):
    st.divider()
    st.subheader("Per-table exports (no join)")
    st.caption("If a multi-table join isn’t possible, export selected columns from each table separately.")
    for t in selected:
        cols = columns_per_table.get(t, [])
        if not cols:
            continue
        st.markdown(f"**{t}**")
        q = f'SELECT {", ".join([f"""\"{c}\"""" for c in cols])} FROM "{t}"'
        try:
            df = pd.read_sql_query(q, conn)
            st.dataframe(df.head(500), use_container_width=True, height=300)
            download_df_buttons(df, base_name=f"{t}_export")
        except Exception as e:
            st.error(f"Query failed for {t}: {e}")

st.divider()
st.caption("Built for Homelens — smart joins on common keys (location_id ↔ Locations.id, la_code, ward_code). If a join isn't possible, export tables individually.")
