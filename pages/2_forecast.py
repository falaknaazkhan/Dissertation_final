#!/usr/bin/env python3
# 2_Forecast.py — Homelens Forecasts (LA-level)
# Models: Auto / ETS / ARIMA / Prophet / CAGR
# Features:
# - DB auto-discovery (single-select)
# - Optional Advanced ETS/ARIMA/Prophet settings (with tooltips)
# - About panel for models/settings
# - Robust ARIMA CI handling (DataFrame or ndarray)
# - Plot titles include model + statsmodels version
# - Per-LA Model Summary expander
# - CSV/XLSX export (openpyxl) with empty-DF guard
# - Presets: save/load/delete + Apply (session_state) + validation
# - Prophet availability checks + clear errors
# - "Test model now" dry-run button (shows resolved model & fallback reason)
# - "Apply model & run forecasts" button to execute
# - Strict mode (no silent fallback when forcing ETS/Prophet)
# - Streamlit rerun shim for new/old versions

import os, glob, json, sqlite3, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from io import BytesIO
from typing import List, Dict, Tuple
# statsmodels: hard dependency
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import statsmodels

from components.ui_theme import apply_theme, topbar, sidebar_brand
# from components.ui_theme_plus import apply_theme, topbar, sidebar_brand

apply_theme()
sidebar_brand()  # optional
topbar(title="HomeLens", subtitle="Housing Analytics", badges=["Local-first","Free"])

warnings.simplefilter("ignore", ConvergenceWarning)
# st.set_page_config(page_title="Homelens Forecasts", page_icon="📈", layout="wide")

# ---------- Streamlit rerun shim ----------
def _rerun():
    try:
        st.rerun()
    except AttributeError:
        st.experimental_rerun()  # for older Streamlit

# ---------- Availability checks ----------
def _is_prophet_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("prophet") is not None
    except Exception:
        return False

PROPHET_AVAILABLE = _is_prophet_available()

# Sidebar info
st.sidebar.info(f" statsmodels {statsmodels.__version__}")
if PROPHET_AVAILABLE:
    st.sidebar.success("Prophet available")
else:
    st.sidebar.warning("Prophet not installed (optional)\nInstall: `py -m pip install prophet holidays`")

# -------------------------------
# Preset I/O
# -------------------------------
PRESET_FILE = Path(__file__).parent / "forecast_presets.json"

def load_presets() -> Dict[str, dict]:
    try:
        if PRESET_FILE.exists():
            with open(PRESET_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}

def save_presets(presets: Dict[str, dict]) -> None:
    try:
        with open(PRESET_FILE, "w", encoding="utf-8") as f:
            json.dump(presets, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"Could not write preset file: {e}")

# -------------------------------
# Utilities: DB discovery & views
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

DEFAULT_SEARCH_DIRS = [".", "./data", "./db", os.path.expanduser("~")]

@st.cache_resource
def get_conn(db_path: str):
    return sqlite3.connect(db_path, check_same_thread=False)

def ensure_views(conn: sqlite3.Connection):
    conn.executescript("""
    DROP VIEW IF EXISTS vw_LA_HousePrices_Annual;
    CREATE VIEW vw_LA_HousePrices_Annual AS
    WITH hp AS (
      SELECT l.la_code, l.la_name, hp.period, hp.median_price
      FROM HousePrices hp
      JOIN Locations l ON hp.location_id = l.id
      WHERE l.geo_level='ward'
    ),
    parsed AS (
      SELECT la_code, la_name, period,
             TRIM(SUBSTR(period, LENGTH(period)-3, 4)) AS year_str,
             median_price
      FROM hp
    )
    SELECT la_code, la_name, CAST(year_str AS INTEGER) AS year,
           AVG(median_price) AS avg_median_price
    FROM parsed
    WHERE year_str GLOB '[0-9][0-9][0-9][0-9]'
      AND period LIKE 'Year ending Dec%'
    GROUP BY la_code, la_name, year;
    """)
    conn.commit()

@st.cache_data
def list_LAs(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        ensure_views(conn)
        return pd.read_sql_query("""
            SELECT DISTINCT la_code, la_name
            FROM vw_LA_HousePrices_Annual
            WHERE la_name IS NOT NULL
            ORDER BY la_name
        """, conn)

@st.cache_data
def get_series(db_path: str, la_code: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        ensure_views(conn)
        df = pd.read_sql_query("""
            SELECT year, avg_median_price AS value
            FROM vw_LA_HousePrices_Annual
            WHERE la_code = ?
            ORDER BY year
        """, conn, params=(la_code,))
    return df.dropna().drop_duplicates(subset=["year"]).reset_index(drop=True)

# -------------------------------
# Data sanity helper (prevents ETS pitfalls)
# -------------------------------
def _series_sanity(y: pd.Series) -> dict:
    info = {
        "n": len(y),
        "has_nan": y.isna().any(),
        "has_nonpositive": np.any(y <= 0),
        "is_constant": (np.nanmax(y) == np.nanmin(y)) if len(y) > 0 else False,
        "suggest": {}
    }
    if info["has_nonpositive"]:
        info["suggest"]["ets_trend"] = "add"
        info["suggest"]["use_boxcox"] = False
    return info

# -------------------------------
# Forecasting core
# -------------------------------
def _safe_ets(y: pd.Series, h: int, trend: str = "add", damped: bool = True, use_boxcox: str | bool = "auto"):
    try:
        model = ExponentialSmoothing(
            y.values,
            trend=("add" if trend == "add" else "mul"),
            damped_trend=bool(damped),
            seasonal=None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True, use_boxcox=use_boxcox)
        fc = fit.forecast(h)
        resid = y.values - fit.fittedvalues
        s = np.nanstd(resid, ddof=1) if len(resid) > 2 else 0.0
        return fc, s
    except Exception:
        return None, None

def _safe_arima(y: pd.Series, h: int, order: tuple[int,int,int] | None = None, candidate_grid: list[tuple[int,int,int]] | None = None):
    if order is not None:
        try:
            fit = SARIMAX(y.values, order=order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            fc = fit.get_forecast(h)
            mean = fc.predicted_mean
            conf = fc.conf_int(alpha=0.05)
            return (mean, conf, float(fit.aic))
        except Exception:
            return None, None, None

    grid = candidate_grid or [(1,1,0), (0,1,1), (1,1,1), (2,1,0), (0,1,2)]
    best = None
    for ord_ in grid:
        try:
            fit = SARIMAX(y.values, order=ord_, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            aic = fit.aic
            if (best is None) or (aic < best[0]):
                best = (aic, fit, ord_)
        except Exception:
            continue
    if best is None:
        return None, None, None
    aic, fit, ord_ = best
    fc = fit.get_forecast(h)
    mean = fc.predicted_mean
    conf = fc.conf_int(alpha=0.05)
    return (mean, conf, float(aic))

def _cagr_forecast(y: pd.Series, h: int):
    if len(y) < 2 or y.iloc[-1] <= 0 or y.iloc[0] <= 0:
        last = y.iloc[-1]
        return np.full(h, last), 0.0
    n_years = len(y) - 1
    cagr = (y.iloc[-1] / y.iloc[0]) ** (1.0 / n_years) - 1.0
    path = [y.iloc[-1] * ((1 + cagr) ** i) for i in range(1, h + 1)]
    return np.array(path), abs(cagr) * y.std()

def _extract_ci_arima(ar_mean, ar_conf):
    if ar_conf is None:
        return None, None, None, None
    if hasattr(ar_conf, "iloc"):
        lo95 = ar_conf.iloc[:,0].values
        hi95 = ar_conf.iloc[:,1].values
    else:
        lo95 = ar_conf[:,0]
        hi95 = ar_conf[:,1]
    half95 = (hi95 - lo95) / 2.0
    yhat = ar_mean.values if hasattr(ar_mean, "values") else np.asarray(ar_mean)
    lo80 = yhat - 0.65 * half95
    hi80 = yhat + 0.65 * half95
    return lo95, hi95, lo80, hi80

# --- Optional: Prophet support ---
# def _safe_prophet(y: pd.Series, h: int, interval_width: float = 0.95,
#                   changepoint_prior_scale: float = 0.05,
#                   n_changepoints: int = 5,
#                   seasonality_mode: str = "additive",
#                   growth: str = "linear"):
#     if not PROPHET_AVAILABLE:
#         return None, None, None
#     try:
#         from prophet import Prophet
#         if hasattr(y, "index") and np.issubdtype(y.index.dtype, np.integer):
#             years = y.index.astype(int).tolist()
#         else:
#             years = list(range(2000, 2000 + len(y)))
#         df = pd.DataFrame({
#             # "ds": pd.to_datetime([f"{yr}-12-31" for yr in years]),
#             "ds": pd.to_datetime(np.asarray(years).astype(str), format="%Y") + pd.offsets.YearEnd(0),

#             "y": y.values
#         })
#         m = Prophet(
#             growth=growth,
#             interval_width=interval_width,
#             changepoint_prior_scale=changepoint_prior_scale,
#             n_changepoints=n_changepoints,
#             seasonality_mode=seasonality_mode,
#             yearly_seasonality=False,
#             weekly_seasonality=False,
#             daily_seasonality=False,
#         )
#         m.fit(df)
#         future = m.make_future_dataframe(periods=h, freq="Y")
#         fcst = m.predict(future).tail(h)
#         mean = fcst["yhat"].to_numpy()
#         lo95 = fcst["yhat_lower"].to_numpy()
#         hi95 = fcst["yhat_upper"].to_numpy()
#         half95 = (hi95 - lo95) / 2.0
#         lo80 = mean - 0.65 * half95
#         hi80 = mean + 0.65 * half95
#         return mean, (lo95, hi95), (lo80, hi80)
#     except Exception:
#         return None, None, None

def _safe_prophet(y: pd.Series, h: int, interval_width: float = 0.95,
                  changepoint_prior_scale: float = 0.05,
                  n_changepoints: int = 5,
                  seasonality_mode: str = "additive",
                  growth: str = "linear"):
    if not PROPHET_AVAILABLE:
        return None, None, None
    try:
        from prophet import Prophet
        # (Optional) silence Plotly message
        import logging
        logging.getLogger("prophet.plot").disabled = True

        if hasattr(y, "index") and np.issubdtype(y.index.dtype, np.integer):
            years = y.index.astype(int).tolist()
        else:
            years = list(range(2000, 2000 + len(y)))

        df = pd.DataFrame({
            # ✅ Remove inference warning (choose either A or B)
            # A) explicit format:
            "ds": pd.to_datetime([f"{yr}-12-31" for yr in years], format="%Y-%m-%d"),
            # B) year-end offset (alternative):
            # "ds": pd.to_datetime(np.asarray(years).astype(str), format="%Y") + pd.offsets.YearEnd(0),
            "y": y.values
        })

        m = Prophet(
            growth=growth,
            interval_width=interval_width,
            changepoint_prior_scale=changepoint_prior_scale,
            n_changepoints=n_changepoints,
            seasonality_mode=seasonality_mode,
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
        )
        m.fit(df)
        future = m.make_future_dataframe(periods=h, freq="Y")
        fcst = m.predict(future).tail(h)
        mean = fcst["yhat"].to_numpy()
        lo95 = fcst["yhat_lower"].to_numpy()
        hi95 = fcst["yhat_upper"].to_numpy()
        half95 = (hi95 - lo95) / 2.0
        lo80 = mean - 0.65 * half95
        hi80 = mean + 0.65 * half95
        return mean, (lo95, hi95), (lo80, hi80)
    except Exception:
        return None, None, None


def best_forecast(
    y: pd.Series,
    h: int,
    eval_last_k: int = 3,
    force: str = "auto",
    ets_params: dict | None = None,
    arima_params: dict | None = None,
    prophet_params: dict | None = None,
    strict: bool = False,   # NEW: if True, don't silently fall back when forced fails
) -> Dict:
    """
    force ∈ {'auto','ets','arima','prophet','cagr'}
    ets_params: {'trend': 'add'|'mul', 'damped': bool, 'use_boxcox': True|False|'auto'}
    arima_params: {'order': (p,d,q)|None, 'candidate_grid': [(p,d,q), ...]|None}
    prophet_params: {'interval_width','changepoint_prior_scale','n_changepoints','seasonality_mode','growth'}
    """
    y = y.dropna()
    result = {"model": None, "yhat": None, "ci80": None, "ci95": None, "details": {}}

    ets_params = ets_params or {}
    ets_trend = ets_params.get("trend", "add")
    ets_damped = ets_params.get("damped", True)
    ets_boxcox = ets_params.get("use_boxcox", "auto")

    arima_params = arima_params or {}
    arima_order = arima_params.get("order", None)
    arima_grid  = arima_params.get("candidate_grid", None)

    # Force CAGR early
    if force.lower() == "cagr":
        fc, scale = _cagr_forecast(y, h)
        result.update({"model":"CAGR (forced)", "yhat": fc, "details":{"scale": float(scale), "statsmodels_version": statsmodels.__version__}})
        return result

    # Fit ETS/ARIMA once (for auto / summaries)
    ets_fc, ets_scale = _safe_ets(y, h, trend=ets_trend, damped=ets_damped, use_boxcox=ets_boxcox)
    ar_mean, ar_conf, ar_aic = _safe_arima(y, h, order=arima_order, candidate_grid=arima_grid)

    # Forced ETS
    if force.lower() == "ets":
        if ets_fc is not None:
            s = float(ets_scale or 0.0)
            result.update({
                "model":"ETS (forced)",
                "yhat": ets_fc,
                "ci80": (ets_fc - 1.28*s, ets_fc + 1.28*s),
                "ci95": (ets_fc - 1.96*s, ets_fc + 1.96*s),
                "details":{"trend": ets_trend, "damped": bool(ets_damped), "boxcox": ets_boxcox, "statsmodels_version": statsmodels.__version__}
            })
            return result
        msg = "ETS failed to fit (check multiplicative trend / Box–Cox / data length)."
        if strict:
            result.update({"model":"ETS (forced) — FAILED", "details":{"fallback": msg}})
            return result  # no fallback when strict
        result["details"]["fallback"] = msg + " Falling back to AUTO."
        force = "auto"

    # Forced ARIMA (kept permissive)
    if force.lower() == "arima":
        if ar_mean is not None:
            lo95, hi95, lo80, hi80 = _extract_ci_arima(ar_mean, ar_conf)
            result.update({
                "model": f"ARIMA (forced{', order='+str(arima_order) if arima_order else ''}{', best AIC '+str(round(ar_aic,1)) if arima_order is None else ''})",
                "yhat": ar_mean.values if hasattr(ar_mean, "values") else np.asarray(ar_mean),
                "ci95": None if lo95 is None else (lo95, hi95),
                "ci80": None if lo80 is None else (lo80, hi80),
                "details":{"order": arima_order, "aic": ar_aic, "statsmodels_version": statsmodels.__version__}
            })
            return result
        msg = "ARIMA failed to fit."
        if strict:
            result.update({"model":"ARIMA (forced) — FAILED", "details":{"fallback": msg}})
            return result
        result["details"]["fallback"] = msg + " Falling back to AUTO."
        force = "auto"

    # Forced Prophet
    if force.lower() == "prophet":
        if not PROPHET_AVAILABLE:
            msg = "Prophet not installed."
            if strict:
                result.update({"model":"Prophet (forced) — UNAVAILABLE", "details":{"fallback": msg}})
                return result
            result.update({"model":"Prophet (requested, unavailable)"})
            result["details"]["fallback"] = msg + " Falling back to AUTO."
            force = "auto"
        else:
            pparams = prophet_params or {}
            mean, ci95, ci80 = _safe_prophet(
                y, h,
                interval_width=pparams.get("interval_width", 0.95),
                changepoint_prior_scale=pparams.get("changepoint_prior_scale", 0.05),
                n_changepoints=pparams.get("n_changepoints", 5),
                seasonality_mode=pparams.get("seasonality_mode", "additive"),
                growth=pparams.get("growth", "linear"),
            )
            if mean is not None:
                result.update({
                    "model": "Prophet (forced)",
                    "yhat": mean,
                    "ci95": ci95,
                    "ci80": ci80,
                    "details": {
                        "statsmodels_version": statsmodels.__version__,
                        "prophet": True,
                        "changepoint_prior_scale": pparams.get("changepoint_prior_scale", 0.05),
                        "n_changepoints": pparams.get("n_changepoints", 5),
                    },
                })
                return result
            msg = "Prophet fit failed (often too-short or flat series)."
            if strict:
                result.update({"model":"Prophet (forced) — FAILED", "details":{"fallback": msg}})
                return result
            result["details"]["fallback"] = msg + " Falling back to AUTO."
            force = "auto"

    # AUTO selection or fallback (ETS vs ARIMA)
    if ets_fc is None and ar_mean is None:
        fc, scale = _cagr_forecast(y, h)
        result.update({"model":"CAGR (auto fallback)", "yhat": fc, "details":{"scale": float(scale), "statsmodels_version": statsmodels.__version__}})
        return result

    def one_step_mae(series: pd.Series, k: int, use="ets"):
        k = min(k, max(0, len(series) - 3))
        if k <= 0: return np.inf
        errs = []
        for i in range(k, 0, -1):
            train, true = series.iloc[:-i], series.iloc[-i]
            if use == "ets":
                fc, _ = _safe_ets(train, 1, trend=ets_trend, damped=ets_damped, use_boxcox=ets_boxcox)
                if fc is None: return np.inf
                errs.append(abs(fc[0] - true))
            else:
                m, _, _ = _safe_arima(train, 1, order=arima_order, candidate_grid=arima_grid)
                if m is None: return np.inf
                errs.append(abs(m[0] - true))
        return float(np.mean(errs)) if errs else np.inf

    ets_mae = one_step_mae(y, eval_last_k, "ets") if ets_fc is not None else np.inf
    ar_mae  = one_step_mae(y, eval_last_k, "arima") if ar_mean is not None else np.inf

    if (ets_mae < ar_mae) or (np.isfinite(ets_mae) and not np.isfinite(ar_mae)):
        s = float(ets_scale or 0.0)
        result["model"] = f"ETS(add, damped={bool(ets_damped)})" if ets_trend=="add" else f"ETS(mul, damped={bool(ets_damped)})"
        result["yhat"]  = ets_fc
        result["ci80"]  = (ets_fc - 1.28*s, ets_fc + 1.28*s)
        result["ci95"]  = (ets_fc - 1.96*s, ets_fc + 1.96*s)
        result["details"] = {"mae": ets_mae, "trend": ets_trend, "damped": bool(ets_damped), "boxcox": ets_boxcox, "statsmodels_version": statsmodels.__version__}
    else:
        result["model"] = f"ARIMA (best AIC {ar_aic:.1f})"
        result["yhat"]  = ar_mean.values if hasattr(ar_mean, "values") else np.asarray(ar_mean)
        lo95, hi95, lo80, hi80 = _extract_ci_arima(ar_mean, ar_conf)
        if lo95 is not None:
            result["ci95"] = (lo95, hi95)
            result["ci80"] = (lo80, hi80)
        result["details"] = {"mae": ar_mae, "aic": ar_aic, "order": arima_order, "grid": arima_grid, "statsmodels_version": statsmodels.__version__}
    return result

# -------------------------------
# Plot, Summary & Export
# -------------------------------
def to_year_index(start_year: int, h: int) -> List[int]:
    return [start_year + i for i in range(1, h + 1)]

def export_download_wrapper(df: pd.DataFrame, base_name: str):
    """Robust CSV/XLSX download buttons that never save a workbook with 0 visible sheets."""
    c1, c2 = st.columns(2)
    with c1:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download CSV", data=csv, file_name=f"{base_name}.csv", mime="text/csv")

    # Ensure at least one visible sheet with some content
    to_write = df
    if not isinstance(df, pd.DataFrame) or df.shape[1] == 0:
        to_write = pd.DataFrame({"note": ["No data to export"]})
    elif df.empty:
        to_write = pd.DataFrame({"note": ["No forecast rows to export"]})

    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as w:
        to_write.to_excel(w, index=False, sheet_name="forecast")
        try:
            wb = w.book
            ws = w.sheets.get("forecast")
            if ws is None:
                ws = wb.create_sheet("forecast")
            ws.sheet_state = "visible"
            wb.active = wb.index(ws)
        except Exception:
            pass

    with c2:
        st.download_button(
            "⬇️ Download Excel",
            data=bio.getvalue(),
            file_name=f"{base_name}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

def render_model_summary(la_name: str, fc_obj: dict,
                         show_adv: bool = False,
                         ets_params_ui: dict | None = None,
                         arima_params_ui: dict | None = None,
                         prophet_params_ui: dict | None = None):
    details = fc_obj.get("details", {}) or {}
    model_name = fc_obj.get("model", "—")
    ver = details.get("statsmodels_version", "—")
    mae = details.get("mae", None)
    aic = details.get("aic", None)

    bullets = []
    bullets.append(f"**Model:** {model_name}")
    if mae is not None and np.isfinite(mae):
        bullets.append(f"**Backtest MAE (last-k):** {mae:,.0f}")
    if aic is not None and np.isfinite(aic):
        bullets.append(f"**AIC:** {aic:,.1f}")
    bullets.append(f"**statsmodels:** {ver}")

    if model_name.lower().startswith("ets"):
        trend = details.get("trend")
        damped = details.get("damped")
        boxcox = details.get("boxcox")
        if trend is not None: bullets.append(f"**ETS trend:** {'additive' if trend=='add' else 'multiplicative'}")
        if damped is not None: bullets.append(f"**Damped trend:** {bool(damped)}")
        if boxcox is not None: bullets.append(f"**Box–Cox:** {boxcox}")
        if show_adv and ets_params_ui:
            bullets.append("**(Advanced) ETS settings used:** " +
                           f"trend={ets_params_ui.get('trend','add')}, "
                           f"damped={bool(ets_params_ui.get('damped', True))}, "
                           f"boxcox={ets_params_ui.get('use_boxcox','auto')}")

    if model_name.lower().startswith("arima"):
        order = details.get("order", None)
        grid = details.get("grid", None)
        if order is not None:
            bullets.append(f"**ARIMA order:** {order}")
        if grid:
            bullets.append(f"**ARIMA candidate grid:** {grid}")
        if show_adv and arima_params_ui:
            if "order" in arima_params_ui and arima_params_ui["order"] is not None:
                bullets.append(f"**(Advanced) Forced order:** {arima_params_ui['order']}")
            elif "candidate_grid" in arima_params_ui and arima_params_ui["candidate_grid"]:
                bullets.append(f"**(Advanced) Candidate grid:** {arima_params_ui['candidate_grid']}")

    if "prophet" in details or model_name.lower().startswith("prophet"):
        cps = details.get("changepoint_prior_scale", None)
        ncp = details.get("n_changepoints", None)
        if cps is not None:
            bullets.append(f"**Prophet changepoint prior scale:** {cps}")
        if ncp is not None:
            bullets.append(f"**Prophet n_changepoints:** {ncp}")
        if show_adv and prophet_params_ui:
            bullets.append("**(Advanced) Prophet settings used:** " +
                           f"cps={prophet_params_ui.get('changepoint_prior_scale',0.05)}, "
                           f"n_changepoints={prophet_params_ui.get('n_changepoints',5)}, "
                           f"growth={prophet_params_ui.get('growth','linear')}")

    if model_name.lower().startswith("cagr"):
        scale = details.get("scale", None)
        if scale is not None and np.isfinite(scale):
            bullets.append(f"**Scale proxy (σ):** {scale:,.0f}")

    # Fallback note if any
    fb = details.get("fallback", None)
    if fb:
        bullets.append(f"**Note:** {fb}")

    with st.expander(f"Model summary — {la_name}", expanded=False):
        st.markdown("\n".join([f"- {b}" for b in bullets]))

# -------------------------------
# ℹ️ About models & settings (help panel)
# -------------------------------
def render_models_help():
    with st.expander("ℹ️ About the forecast models & advanced settings", expanded=False):
        badge = "✅ available" if PROPHET_AVAILABLE else "⚠️ not installed"
        st.markdown(f"""
### Models
**Auto (recommended)**  
Chooses between ETS and ARIMA using a tiny backtest (recent errors). Falls back to CAGR if the history is too short.

**ETS — Exponential Smoothing**  
Good when the series is a smooth level with a gentle trend (typical for annual house prices).
- Pros: robust, stable long-run behaviour (esp. with damping).
- Cons: not great with sudden jumps or strong cycles.

**ARIMA**  
A “statistical” model that explains how each value depends on recent values and recent changes.
- Pros: can adapt to patterns in the run of changes.
- Cons: requires enough history; can be unstable on very short series.

**Prophet** ({badge})  
Piecewise-linear (or logistic) trend with automatic changepoints.  
- Pros: handles **trend breaks** better; great for richer (e.g., monthly/daily) data.  
- Cons: heavier dependency; on short annual series, ETS/ARIMA often suffice.

**CAGR**  
Simple growth based on start→end average rate.  
- Pros: works even with very short history.  
- Cons: ignores year-to-year ups/downs.

---

### Advanced settings (optional)

**ETS options**
- **Trend type**
  - *Additive*: adds a roughly fixed amount each year (e.g., +£3k/yr).  
  - *Multiplicative*: percentage-like growth (e.g., +3%/yr).
- **Damped trend** — prevents the line from exploding in the far future.
- **Box–Cox transformation** — stabilises variance when values are positive.

**ARIMA options**
- **Order (p, d, q)** — p: AR lags; d: differencing; q: MA lags.  
- **Candidate grid** — provide several (p,d,q); the app picks the lowest AIC.

**Prophet options**
- **Changepoint prior scale** (flexibility): higher → more wiggles; lower → smoother trend.  
- **n_changepoints**: number of possible trend shifts.  
- **Growth**: linear or logistic.  
- **Seasonality mode**: usually irrelevant for annual data.

""")

# -------------------------------
# UI
# -------------------------------
st.title("Homelens: House Price Forecasts")

with st.sidebar:
    st.header("Select database")
    dbs = find_databases(DEFAULT_SEARCH_DIRS)
    if not dbs:
        st.error("No .db files found. Place one in this folder (or ./data / ./db).")
    display_names = [os.path.basename(p) for p in dbs]
    db_index = st.selectbox(
        "Available databases",
        options=list(range(len(display_names))),
        format_func=(lambda i: display_names[i] if dbs else "—"),
        disabled=(len(dbs)==0),
        key="db_select",
        help="Pick one database discovered in the app folder, ./data, ./db, or your home folder. Only one DB can be active."
    )
    if st.button("🔄 Refresh", help="Rescan folders for newly added .db files."):
        _rerun()

if not dbs: st.stop()
DB_PATH = dbs[db_index]; conn = get_conn(DB_PATH)

# Pick LAs
las = list_LAs(DB_PATH)
la_names = las["la_name"].tolist()
la_lookup = dict(zip(las["la_name"], las["la_code"]))

# Forecast setup + optional advanced settings
st.subheader("Forecast setup")
col1, col2, col3, col4 = st.columns([3,1.2,1.2,1.8])
with col1:
    picked_las = st.multiselect(
        "Choose Local Authority",
        options=la_names,
        default=la_names[:1],
        key="las_select",
        help="Pick one or more LAs to forecast. Data is aggregated to LA-year from ward-level prices."
    )
with col2:
    horizon = st.number_input(
        "Horizon (years)", min_value=1, max_value=25, value=5, step=1,
        key="horizon",
        help="How many future years to forecast."
    )
with col3:
    last_k = st.slider(
        "Backtest K", min_value=0, max_value=5, value=3,
        key="last_k",
        help="For Auto selection: compare recent one-step errors over the last K years."
    )
with col4:
    model_choice = st.selectbox(
        "Forecast model",
        options=["auto", "ETS (Exponential Smoothing)", "ARIMA", "Prophet", "CAGR"],
        index=0,
        key="model_choice",
        help="Auto compares ETS vs ARIMA (fallback to CAGR). You can also force ETS/ARIMA/Prophet/CAGR."
    )

# Strict mode (no silent fallback on forced models)
strict_force = st.checkbox(
    "Strict model selection (don’t fall back if forced model fails)",
    value=True,
    help="When ON: if you force ETS/ARIMA/Prophet and it fails, you’ll get an error instead of a silent fallback."
)

show_adv = st.checkbox(
    "Advanced model settings (optional)",
    value=False,
    key="show_adv",
    help="Toggle to expose ETS/ARIMA/Prophet tuning. Leave OFF for sensible defaults."
)

# Optional help panel
render_models_help()

# Prepare optional params to pass
ets_params_ui: Dict = {}
arima_params_ui: Dict = {}
prophet_params_ui: Dict = {}

if show_adv:
    st.markdown("#### Advanced settings")
    tab_ets, tab_arima, tab_prophet = st.tabs(["ETS options", "ARIMA options", "Prophet options"])

    with tab_ets:
        ets_trend_choice = st.selectbox(
            "Trend type", options=["additive", "multiplicative"], index=0, key="ets_trend",
            help="Additive: fixed yearly change. Multiplicative: % growth each year."
        )
        ets_damped = st.checkbox(
            "Damped trend", value=True, key="ets_damped",
            help="Prevents forecasts from exploding far out — usually keep this ON."
        )
        ets_boxcox_choice = st.selectbox(
            "Box–Cox transformation", options=["auto", "off", "on"], index=0, key="ets_boxcox",
            help="Variance stabilisation when values are positive. Auto lets the model decide."
        )
        ets_params_ui = {
            "trend": "add" if ets_trend_choice == "additive" else "mul",
            "damped": bool(ets_damped),
            "use_boxcox": {"auto":"auto","off":False,"on":True}[ets_boxcox_choice]
        }

    with tab_arima:
        mode = st.radio(
            "ARIMA mode", options=["Use specific (p,d,q)", "Use candidate grid"],
            index=1, horizontal=True, key="arima_mode",
            help="Either set an exact order, or provide a small grid for AIC-based selection."
        )
        if st.session_state.arima_mode == "Use specific (p,d,q)":
            p = st.number_input("p (AR lags)", 0, 5, 1, step=1, key="arima_p",
                                help="How many previous years the model uses.")
            d = st.number_input("d (diff. order)", 0, 2, 1, step=1, key="arima_d",
                                help="How many times to difference (1 removes a linear trend).")
            q = st.number_input("q (MA lags)", 0, 5, 1, step=1, key="arima_q",
                                help="How much we adjust for last year's shock/noise.")
            arima_params_ui = {"order": (int(p), int(d), int(q))}
        else:
            st.caption("Define a small grid. Example rows: 1,1,0  |  0,1,1  |  1,1,1")
            txt = st.text_area(
                "Candidate orders (one per line, comma-separated p,d,q)",
                value="1,1,0\n0,1,1\n1,1,1",
                key="arima_grid_text",
                help="The app will try each order and pick the lowest AIC."
            )
            grid = []
            for line in st.session_state.arima_grid_text.splitlines():
                parts = [s.strip() for s in line.split(",") if s.strip()]
                if len(parts)==3 and all(p.isdigit() for p in parts):
                    grid.append(tuple(int(x) for x in parts))
            arima_params_ui = {"candidate_grid": grid or None}

    with tab_prophet:
        pr_chg = st.slider("Changepoint prior scale", 0.001, 0.5, 0.05, step=0.005, key="pr_chg",
                           help="Higher → more flexible trend (more wiggles). Lower → smoother trend.")
        pr_ncp = st.number_input("Number of changepoints", 0, 25, 5, step=1, key="pr_ncp",
                                 help="Where trend may shift; auto-placed in the history.")
        pr_mode = st.selectbox("Seasonality mode", ["additive", "multiplicative"], index=0, key="pr_mode",
                               help="Only relevant if you later enable seasonality on higher-frequency data.")
        pr_growth = st.selectbox("Growth", ["linear", "logistic"], index=0, key="pr_growth",
                                 help="Use logistic if you set a carrying capacity (not typical here).")
        prophet_params_ui = {
            "interval_width": 0.95,
            "changepoint_prior_scale": float(pr_chg),
            "n_changepoints": int(pr_ncp),
            "seasonality_mode": pr_mode,
            "growth": pr_growth,
        }

# Normalize dropdown choice to force flag
choice_map = {
    "auto": "auto",
    "ETS (Exponential Smoothing)": "ets",
    "ARIMA": "arima",
    "Prophet": "prophet",
    "CAGR": "cagr",
}
force_flag = choice_map.get(st.session_state.model_choice, "auto")

st.caption("Auto mode tries **ETS (damped trend)** vs **ARIMA**. If both fail or history is short, it falls back to **CAGR**.")

# -------------------------------
# Presets UI (with Apply + validation)
# -------------------------------
st.subheader("Presets")
presets = load_presets()
preset_names = sorted(presets.keys())

colp1, colp2, colp3, colp4 = st.columns([2,2,1.2,1.2])
with colp1:
    chosen_preset = st.selectbox(
        "Load preset", options=["(none)"] + preset_names, index=0, key="preset_load",
        help="Select a saved preset to preview/apply its settings."
    )
with colp2:
    new_preset_name = st.text_input(
        "Save as (new name)", value="", key="preset_name",
        help="Type a name and click Save to store the current configuration."
    )
with colp3:
    do_save = st.button("💾 Save", help="Save the current horizon/model/advanced settings as a named preset.")
with colp4:
    do_delete = st.button("🗑️ Delete",
                          disabled=(st.session_state.preset_load == "(none)"),
                          help="Delete the selected preset from disk.")

# Save preset
if do_save:
    name = st.session_state.preset_name.strip()
    if not name:
        st.error("Enter a preset name to save.")
    elif name in presets:
        st.error("A preset with that name already exists. Choose a different name.")
    else:
        presets[name] = {
            "horizon": int(st.session_state.horizon),
            "last_k": int(st.session_state.last_k),
            "model_choice": st.session_state.model_choice,
            "show_adv": bool(st.session_state.show_adv),
            "ets_params_ui": (ets_params_ui if st.session_state.show_adv else None),
            "arima_params_ui": (arima_params_ui if st.session_state.show_adv else None),
            "prophet_params_ui": (prophet_params_ui if st.session_state.show_adv else None),
        }
        save_presets(presets)
        st.success(f"Saved preset '{name}'. Re-open the dropdown to see it listed.")

# Delete preset
if do_delete and st.session_state.preset_load in presets:
    del presets[st.session_state.preset_load]
    save_presets(presets)
    st.success(f"Deleted preset '{st.session_state.preset_load}'.")
    _rerun()

# Apply preset button (with validation)
if st.session_state.preset_load != "(none)" and st.session_state.preset_load in presets:
    p = presets[st.session_state.preset_load]
    c1, c2 = st.columns([4,1])
    with c1:
        st.info(
            "Preset selected:\n"
            f"- horizon={p.get('horizon')}, last_k={p.get('last_k')}\n"
            f"- model={p.get('model_choice')}, show_adv={p.get('show_adv')}\n"
            f"- ETS={p.get('ets_params_ui')}\n"
            f"- ARIMA={p.get('arima_params_ui')}\n"
            f"- Prophet={p.get('prophet_params_ui')}\n"
        )
    with c2:
        if st.button("✅ Apply preset", help="Apply these settings to the controls now."):
            preset_model = p.get("model_choice")
            valid_models = set(choice_map.keys())
            if preset_model not in valid_models:
                st.error(f"Preset error: unknown model '{preset_model}'. Not applying.")
            elif preset_model == "Prophet" and not PROPHET_AVAILABLE:
                st.error("Preset error: Prophet selected in preset, but Prophet is not installed. Not applying.")
            else:
                st.session_state.horizon = int(p.get("horizon", st.session_state.horizon))
                st.session_state.last_k = int(p.get("last_k", st.session_state.last_k))
                st.session_state.model_choice = preset_model
                st.session_state.show_adv = bool(p.get("show_adv", st.session_state.show_adv))

                # Advanced ETS
                ets_p = p.get("ets_params_ui") or {}
                try:
                    if ets_p:
                        st.session_state.ets_trend = "additive" if ets_p.get("trend","add") == "add" else "multiplicative"
                        st.session_state.ets_damped = bool(ets_p.get("damped", True))
                        boxc = ets_p.get("use_boxcox", "auto")
                        st.session_state.ets_boxcox = "on" if boxc is True else ("off" if boxc is False else "auto")
                except Exception:
                    st.error("Preset ETS settings malformed — ignored.")

                # Advanced ARIMA
                ar_p = p.get("arima_params_ui") or {}
                try:
                    if ar_p:
                        if ar_p.get("order") is not None:
                            st.session_state.arima_mode = "Use specific (p,d,q)"
                            p_, d_, q_ = ar_p["order"]
                            st.session_state.arima_p = int(p_)
                            st.session_state.arima_d = int(d_)
                            st.session_state.arima_q = int(q_)
                        elif ar_p.get("candidate_grid"):
                            st.session_state.arima_mode = "Use candidate grid"
                            st.session_state.arima_grid_text = "\n".join(",".join(map(str, t)) for t in ar_p["candidate_grid"])
                except Exception:
                    st.error("Preset ARIMA settings malformed — ignored.")

                # Advanced Prophet
                pr_p = p.get("prophet_params_ui") or {}
                try:
                    if pr_p:
                        st.session_state.pr_chg = float(pr_p.get("changepoint_prior_scale", 0.05))
                        st.session_state.pr_ncp = int(pr_p.get("n_changepoints", 5))
                        st.session_state.pr_mode = pr_p.get("seasonality_mode", "additive")
                        st.session_state.pr_growth = pr_p.get("growth", "linear")
                except Exception:
                    st.error("Preset Prophet settings malformed — ignored.")

                _rerun()

# -------------------------------
# 🧪 Test & ✅ Apply buttons
# -------------------------------
if "do_run" not in st.session_state:
    st.session_state.do_run = False

def _dry_run_model_on_la(db_path: str, la_code: str, horizon: int, last_k: int, force_flag: str,
                         ets_ui: dict | None, arima_ui: dict | None, prophet_ui: dict | None,
                         strict: bool = True) -> Tuple[bool, str]:
    """Try fitting the chosen model with small horizon; returns (ok,msg)."""
    try:
        ser = get_series(db_path, la_code)
        if ser.empty:
            return False, "No history for the selected LA."
        y = ser["value"].astype(float).dropna()

        # Pre-sanity for ETS pitfalls
        san = _series_sanity(y)
        if ets_ui:
            if ets_ui.get("trend") == "mul" and san["has_nonpositive"]:
                ets_ui = dict(ets_ui)  # copy
                ets_ui["trend"] = "add"
            if ets_ui.get("use_boxcox") in ("auto", True) and san["has_nonpositive"]:
                ets_ui = dict(ets_ui)
                ets_ui["use_boxcox"] = False

        # Guard Prophet availability
        if force_flag == "prophet" and not PROPHET_AVAILABLE:
            return False, "Prophet is not installed."

        fc_obj = best_forecast(
            y, h=max(1, min(2, int(horizon))),
            eval_last_k=int(last_k),
            force=force_flag,
            ets_params=(ets_ui or None),
            arima_params=(arima_ui or None),
            prophet_params=(prophet_ui or None),
            strict=strict,
        )
        if fc_obj.get("yhat") is None:
            reason = fc_obj.get("details", {}).get("fallback", "Model failed to produce a forecast.")
            return False, reason
        if np.any(~np.isfinite(np.asarray(fc_obj["yhat"]))):
            return False, "Model produced non-finite values."
        fb = fc_obj.get("details", {}).get("fallback", "")
        note = f" — {fb}" if fb else ""
        return True, f"OK — {fc_obj.get('model','model')} produced a valid forecast{note}"
    except Exception as e:
        return False, f"Error: {e}"

c_test, c_apply = st.columns([1,1])
with c_test:
    if st.button("🧪 Test model now", help="Dry-run the selected model/settings on the first chosen LA (no plot)."):
        if not st.session_state.las_select:
            st.warning("Please select at least one LA to test.")
        else:
            la0 = la_lookup[st.session_state.las_select[0]]
            resolved_force = choice_map.get(st.session_state.model_choice, "auto")
            ok, msg = _dry_run_model_on_la(
                DB_PATH, la0, st.session_state.horizon, st.session_state.last_k, resolved_force,
                (ets_params_ui if st.session_state.show_adv else None),
                (arima_params_ui if st.session_state.show_adv else None),
                (prophet_params_ui if st.session_state.show_adv else None),
                strict=strict_force,
            )
            st.caption(f"Resolved model for test: **{st.session_state.model_choice}** → `force='{resolved_force}'` (strict={strict_force})")
            (st.success if ok else st.error)(msg)

with c_apply:
    if st.button("✅ Apply model & run forecasts", help="Use the current selections to generate forecasts."):
        st.session_state.do_run = True
        _rerun()

# -------------------------------
# Run forecasts (gated by Apply; with availability guard & ETS auto-fixes)
# -------------------------------
def to_year_index(start_year: int, h: int) -> List[int]:
    return [start_year + i for i in range(1, h + 1)]

if not st.session_state.do_run:
    st.info("Choose your settings, optionally **🧪 Test model**, then click **✅ Apply model & run forecasts**.")
    st.stop()

all_exports = []

# Hard guard: if Prophet forced but unavailable, show blocking error
if force_flag == "prophet" and not PROPHET_AVAILABLE:
    st.error("Selected model 'Prophet' is currently unavailable (library not installed). "
             "Install with `py -m pip install prophet holidays`, or choose another model.")
else:
    for la in st.session_state.las_select:
        la_code = la_lookup.get(la)
        ser = get_series(DB_PATH, la_code)
        if ser.empty:
            st.warning(f"No data for {la}")
            continue

        y = ser["value"].astype(float).dropna()
        last_year = int(ser["year"].max())

        # Auto-fixes for ETS pitfalls based on data sanity
        san = _series_sanity(y)
        ets_params_effective = (ets_params_ui if st.session_state.show_adv else None)
        if ets_params_effective:
            if ets_params_effective.get("trend") == "mul" and san["has_nonpositive"]:
                st.warning(f"{la}: ETS multiplicative trend is not valid with non-positive values. Switching to additive for this run.")
                ets_params_effective = dict(ets_params_effective)
                ets_params_effective["trend"] = "add"
            if ets_params_effective.get("use_boxcox") in ("auto", True) and san["has_nonpositive"]:
                st.info(f"{la}: Box–Cox disabled due to non-positive values.")
                ets_params_effective = dict(ets_params_effective)
                ets_params_effective["use_boxcox"] = False

        fc_obj = best_forecast(
            y, h=int(st.session_state.horizon),
            eval_last_k=int(st.session_state.last_k),
            force=force_flag,
            ets_params=ets_params_effective,
            arima_params=(arima_params_ui if st.session_state.show_adv else None),
            prophet_params=(prophet_params_ui if st.session_state.show_adv else None),
            strict=strict_force,
        )

        # Strict handling: if forced model failed, don't fall back & don't plot
        if strict_force and force_flag in ("ets","arima","prophet") and (fc_obj.get("yhat") is None):
            reason = fc_obj.get("details", {}).get("fallback", "Forced model failed.")
            st.error(f"{la}: {reason}")
            continue

        # If user forced Prophet and it was unavailable/failed (non-strict path may have returned fallback/AUTO)
        if force_flag == "prophet" and (fc_obj.get("yhat", None) is None):
            st.error(f"{la}: Selected model 'Prophet' is unavailable or failed to run.")
            continue

        future_years = to_year_index(last_year, int(st.session_state.horizon))
        df_fc = pd.DataFrame({"year": future_years, "yhat": np.asarray(fc_obj["yhat"], dtype=float)})
        if fc_obj["ci95"] is not None:
            lo95, hi95 = fc_obj["ci95"]; df_fc["lo95"], df_fc["hi95"] = lo95, hi95
        if fc_obj["ci80"] is not None:
            lo80, hi80 = fc_obj["ci80"]; df_fc["lo80"], df_fc["hi80"] = lo80, hi80

        fig, ax = plt.subplots(figsize=(8,5))
        ax.plot(ser["year"], ser["value"], marker="o", label="History")
        ax.plot(df_fc["year"], df_fc["yhat"], marker="o", label="Forecast")
        if {"lo95","hi95"}.issubset(df_fc.columns):
            ax.fill_between(df_fc["year"], df_fc["lo95"], df_fc["hi95"], alpha=0.2, label="95% CI")
        if {"lo80","hi80"}.issubset(df_fc.columns):
            ax.fill_between(df_fc["year"], df_fc["lo80"], df_fc["hi80"], alpha=0.2, label="80% CI")
        ax.set_xlabel("Year"); ax.set_ylabel("Average median house price (£)")
        ax.set_title(f"{la} — {fc_obj['model']} — (statsmodels {statsmodels.__version__})")
        ax.legend()
        st.pyplot(fig)

        render_model_summary(
            la_name=la,
            fc_obj=fc_obj,
            show_adv=st.session_state.show_adv,
            ets_params_ui=(ets_params_effective if st.session_state.show_adv else None),
            arima_params_ui=(arima_params_ui if st.session_state.show_adv else None),
            prophet_params_ui=(prophet_params_ui if st.session_state.show_adv else None),
        )

        # Export (history + forecast)
        df_hist = ser.rename(columns={"value":"price"}); df_hist["type"]="history"; df_hist["la_name"]=la
        df_fc2  = df_fc.copy(); df_fc2["type"]="forecast"; df_fc2["la_name"]=la
        merged  = pd.concat([df_hist, df_fc2], ignore_index=True)
        all_exports.append(merged)

# Combined export
st.markdown("### Download combined results")
if all_exports:
    final = pd.concat(all_exports, ignore_index=True)
else:
    # exporter will add a friendly placeholder sheet
    final = pd.DataFrame()
export_download_wrapper(final, base_name="homelens_forecasts")
