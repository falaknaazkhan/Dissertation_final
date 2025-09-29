#!/usr/bin/env python3
# pages/0_Help.py — User Guide / Help Center for HomeLens

import os
from pathlib import Path
import textwrap
import requests
import streamlit as st
from components.ui_theme import apply_theme, topbar, sidebar_brand
# from components.ui_theme_plus import apply_theme, topbar, sidebar_brand

apply_theme()
sidebar_brand()  # optional
topbar(title="HomeLens", subtitle="Housing Analytics", badges=["Local-first","Free"])

# st.set_page_config(page_title="Help & User Guide", page_icon="❓", layout="wide")

# ---- Shared context pulled from Home.py (with fallbacks) ----
ACTIVE_DB = st.session_state.get("active_db_path", "")
DOCS_DIR  = st.session_state.get("docs_folder", "")
LLM_MODEL = st.session_state.get("llm_model", "mistral")
EMB_MODEL = st.session_state.get("embed_model", "nomic-embed-text")

# ---- Small helpers ----
def path_exists(p: str) -> bool:
    try:
        return bool(p) and Path(p).exists()
    except Exception:
        return False

def ollama_status() -> tuple[bool, str]:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        r.raise_for_status()
        data = r.json()
        names = {m.get("name","").split(":")[0] for m in data.get("models", [])}
        missing = []
        for want in [LLM_MODEL, EMB_MODEL]:
            if want and want not in names:
                missing.append(want)
        if missing:
            return False, f"Ollama is running but missing models: {', '.join(missing)}. Pull them with `ollama pull <model>`."
        return True, "Ollama is running and required models are available."
    except Exception as e:
        return False, f"Ollama not reachable at http://localhost:11434. Start it with `ollama serve` (or the Windows service). Details: {e}"

# ---- Fancy header ----
st.title("Help & User Guide")
st.caption("Welcome to **HomeLens** — a lightweight housing analytics platform with forecasting and local RAG.")

# ---- Hero blocks: Quick Start & System status ----
colA, colB = st.columns([1.3, 1])
with colA:
    st.markdown("""
### Quick Start
1. **Pick the active database** in the sidebar (Home → *Global Settings*).
2. Visit **Data Explorer** to browse and export selected columns.
3. Go to **Forecasting** to run ARIMA/ETS/Prophet on time series.
4. Use **RAG Assistant** to ask natural-language questions across your DB + docs.
5. Check **Human Summary** for curated, human-readable insights by ethnicity/year.
6. See **Data Summary** for schema, missingness, numeric stats, and correlations.
""")
with colB:
    st.markdown("### System Status")
    # DB
    if path_exists(ACTIVE_DB):
        st.success(f"Active DB: `{Path(ACTIVE_DB).name}`")
    else:
        st.warning("No active DB selected yet. Choose one in the sidebar (Home → Global Settings).")
    # Docs
    if path_exists(DOCS_DIR):
        st.info(f"Docs folder: `{DOCS_DIR}`")
    else:
        st.caption("Docs folder not set/found — only affects the RAG pages.")
    # Ollama check button
    if st.button("Check Ollama & models"):
        ok, msg = ollama_status()
        (st.success if ok else st.error)(msg)

st.markdown("---")

# ---- Navigation overview ----
st.subheader(" Navigation Overview")
st.markdown("""
- **Left sidebar**: Global settings (database, docs folder, LLM/embedding models), plus page navigation.
- **Top page selector**: Streamlit’s built-in page menu (if enabled).
- **Pages**:
    - **Home** — landing page and global settings.
    - **Data Explorer** — pick columns across tables, join when possible, export CSV/XLS.
    - **Forecasting** — compare models (ARIMA, ETS, Prophet). Advanced settings + presets.
    - **RAG Assistant** — chat UI over your DB + folder docs. Sources are always shown.
    - **Human Summary** — restricted, human-friendly narratives (ethnicity/year leaders, etc.).
    - **Data Summary** — structural overview: schema, missingness, top categories, correlations.
""")

# ---- Tabs for detailed docs ----
tab_overview, tab_howto, tab_pages, tab_faq, tab_shortcuts, tab_troubleshoot = st.tabs(
    ["Overview", "How-to Tasks", "Page Reference", "FAQ", "Shortcuts", "Troubleshooting"]
)

with tab_overview:
    st.markdown("""
### What makes HomeLens different?
- **Local-first & free**: uses your local SQLite DBs and files. No paid services.
- **RAG you control**: embeddings + retrieval persist on disk; rebuild only when you decide.
- **Human-readable summaries**: tailored narratives (e.g., “which ethnicity was highest and when”).
- **Strong guard-rails**: restricted pages (e.g. Human Summary) hide raw doc/index tables from users.
- **Transparent**: sources displayed in RAG answers; forecasts explain their method & metrics.
""")

with tab_howto:
    st.markdown("### Common Tasks")
    st.markdown("""
**1) Explore a table and export columns**
- Go to **Data Explorer** → select a **single database** from the dropdown.
- Choose table(s). If join is possible, you'll see joined preview; otherwise export per-table.
- Click **Download CSV/XLS**.

**2) Forecast a time series**
- Go to **Forecasting** → pick a dataset & series column.
- Select a model (ARIMA/ETS/Prophet). Optionally open **Advanced** to tune (seasonality, differencing, etc.).
- Click **Apply model** → view forecast, error bands, and metrics. Download results from the export section.

**3) Ask natural-language questions**
- Go to **RAG Assistant** → build the index once (or reuse the cached one).
- Ask: “*What is Oxford City council tax?*” or “*Summarise latest fuel poverty by ethnicity.*”
- See the **answer + sources**. Adjust **Retriever k** and LLM **max tokens** for speed.

**4) Show curated insights only**
- Go to **Human Summary** → choose a whitelist dataset (e.g., `age_of_first_time_buyers_data`).
- Read the **narrative** (highest group & year, latest year top-5) with a small supporting table.
- Raw doc tables are **not accessible** here by design.

**5) Structural overview**
- Go to **Data Summary** → select a table.
- See schema & missingness, numeric stats, top categories, date coverage, a correlation heatmap, and a plain-English summary.
""")

with tab_pages:
    st.markdown("### Page Reference (What each page does)")
    st.markdown("""
**Home**
- Choose active DB (auto-detected in `Backend/actual_data`), docs folder, and LLM/embedding models.

**Data Explorer**
- For non-technical users: clean column names, smart tooltips, and export buttons.
- Prevents selecting **multiple databases at once** to avoid confusion.
- If a join isn’t possible, it lets users export **per-table** instead.

**Forecasting**
- Models: **ARIMA**, **ETS**, **Prophet** (optional if library present).
- Compare models; apply presets; optional **Apply model** button; errors when wrong preset is chosen.
- If a model’s library is missing, the UI shows “model unavailable”.

**RAG Assistant**
- Local **Ollama + Chroma**; embeddings persist on disk.
- **Fast** defaults: small chunks, MMR retriever, capped tokens.
- **Force rebuild** index only when you want; otherwise reuse embeddings.

**Human Summary**
- **Whitelisted tables only** (e.g., first-time buyers, fuel poverty, home ownership, etc.).
- Narratives: “which ethnicity was highest and **in which year**” + **latest year top-5**.
- Hides doc/index tables by design.

**Data Summary**
- Table preview; schema & missingness; numeric stats; top categories; date coverage; correlation heatmap.
- Optional local LLM narrative if Ollama is running.
""")

with tab_faq:
    st.markdown("### Frequently Asked Questions")
    st.markdown("""
**Q: Why can’t I see all tables on the Human Summary page?**  
A: It’s intentionally **restricted** to human-friendly datasets. Doc/index tables are hidden.

**Q: RAG is slow the first time. Is that normal?**  
A: Yes. The first call warms the model. After that, use the cached index. You can also lower **Retriever k** and **max tokens**.

**Q: Forecast still says ARIMA even after I pick ETS/Prophet. Why?**  
A: When a selected model fails or is unavailable, the app **falls back** to the last model that produced a valid forecast, and shows a clear notice.

**Q: I rebuilt the RAG index accidentally. How do I avoid that?**  
A: The index persists on disk and **won’t rebuild** unless you click “Force rebuild” or change the source files/models.

**Q: Can I upload PDFs/Excels for RAG?**  
A: Yes — place them in your docs folder (shown in the sidebar). Supported: CSV, Excel (xls/xlsx/ods), PDF, DOCX, TXT/MD.
""")

with tab_shortcuts:
    st.markdown("### Handy Tips")
    st.markdown("""
- **Speed up RAG**: `Retriever k = 2–3`, `max tokens = 256`, use a smaller model (e.g. `mistral`).
- **Clear cache**: Rerun with “Clear cache” (Streamlit menu) if widgets get stuck.
- **Sane exports**: Prefer CSV for large extracts; Excel for compact summaries.
- **Charts**: Forecast charts load faster if you keep the horizon small for experiments.
""")

with tab_troubleshoot:
    st.markdown("### Troubleshooting")
    with st.expander("RAG index keeps rebuilding"):
        st.markdown("""
- Ensure **persist directory** is writable.
- Don’t click **Force rebuild** unless you need to.
- Changing docs/DB files or embedding model will trigger a rebuild by design (manifest fingerprint).
""")
    with st.expander("Prophet/ETS unavailable"):
        st.markdown("""
- Install optional libs in your environment:
  - `prophet` or `cmdstanpy` for Prophet
  - `statsmodels` for ETS/ARIMA
- The UI will show an **“unavailable”** badge otherwise.
""")
    with st.expander("Excel export error: At least one sheet must be visible"):
        st.markdown("""
- We fixed this in the exporter by adding a tiny fallback sheet when no content is selected.
- Update to the latest version of the app files.
""")
    with st.expander("Ollama not found in terminal"):
        st.markdown("""
- On Windows, add `C:\\Users\\<you>\\AppData\\Local\\Programs\\Ollama` to **PATH** (User variables).
- Open a **new** terminal after updating PATH.
- Test with:
ollama --version
ollama list
    """)

st.markdown("---")
st.subheader(" Quick Self-Check")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Database**")
    if path_exists(ACTIVE_DB):
        st.success(f"Found: `{Path(ACTIVE_DB).name}`")
    else:
        st.error("No active DB selected.")
with c2:
    st.markdown("**Docs Folder**")
    if path_exists(DOCS_DIR):
        st.success("Docs folder available")
    else:
        st.warning("Docs folder not set (RAG still works over DB).")
with c3:
    st.markdown("**Ollama (local LLM)**")
    if st.button("Run quick check"):
        ok, msg = ollama_status()
        (st.success if ok else st.error)(msg)

st.caption("Need something else on this Help page — like embedded demos or GIFs? I can add that too.")
