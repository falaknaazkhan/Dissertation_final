#!/usr/bin/env python3
# pages/4_RAG_Hub.py — Chat UI for local RAG (SQLite + folder docs) with simple SQL aggregation
# Optimized for speed + persistence (reopen index on refresh; rebuild only on demand).
# Uses Ollama (Mistral/Mixtral) + Chroma + LangChain. No paid services.

import os, glob, re, platform, sqlite3, warnings, requests, json, hashlib, time
from pathlib import Path
from typing import List, Optional, Dict, Tuple, Any

import pandas as pd
import streamlit as st

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document
from components.ui_theme import apply_theme, topbar, sidebar_brand
# from components.ui_theme_plus import apply_theme, topbar, sidebar_brand

apply_theme()
sidebar_brand()  # optional
topbar(title="HomeLens", subtitle="Housing Analytics", badges=["Local-first","Free"])

warnings.filterwarnings("ignore")
# st.set_page_config(page_title="RAG Hub (Chat, Fast + Persistent)", page_icon="⚡", layout="wide")

# --- Rebuild control (set to True only when you want to force re-embedding) ---
FORCE_REBUILD = False  # toggle True -> run once -> set back to False

# ----------------------------------
# Shared context (from Home.py), with fallbacks
# ----------------------------------
LLM_DEFAULT = st.session_state.get("llm_model", "mistral")
EMB_DEFAULT = st.session_state.get("embed_model", "nomic-embed-text")
DOCS_DIR_DEFAULT = st.session_state.get(
    "docs_folder",
    r"C:\Users\falak\Downloads\ALL_trail\6-09-2025\App\Backend\Data_for_db2"
)
DB_DIR = r"C:\Users\falak\Downloads\ALL_trail\6-09-2025\App\Backend\actual_data"
DB_GLOB_DEFAULT = str(Path(DB_DIR) / "*.db")
PERSIST_DIR_DEFAULT = "./chroma_index_ui"
COLLECTION_NAME = "rag_hub_chat_fast"
OLLAMA_URL = "http://localhost:11434"

# ----------------------------------
# Helpers / health checks
# ----------------------------------
def _win_hints():
    return (
        "Windows hints:\n"
        "- Check service: `Get-Service Ollama`\n"
        "- Start service: `Start-Service Ollama`\n"
        "- Manual run:    `ollama serve`\n"
        "If not installed: https://ollama.ai/download"
    )

@st.cache_data(show_spinner=False)
def ollama_status() -> dict | None:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None

def ensure_ollama_and_models(llm: str, emb: str):
    tags = ollama_status()
    if tags is None:
        msg = "❌ Ollama API not reachable at http://localhost:11434.\n"
        if platform.system().lower().startswith("win"): msg += _win_hints()
        else: msg += "Start it with `ollama serve`."
        st.error(msg); st.stop()
    names = {m.get("name","").split(":")[0] for m in tags.get("models", [])}
    missing = [m for m in (llm, emb) if m not in names]
    if missing:
        st.error("Ollama running, but missing: " + ", ".join(missing) + "\nPull with: `ollama pull <model>`")
        st.stop()

# ----------------------------------
# Loaders: docs & databases
# ----------------------------------
def load_documents_from_folder(folder: Path, max_rows: int = 2000) -> List[Document]:
    docs: List[Document] = []
    if not folder.exists(): return docs
    for p in folder.rglob("*"):
        if not p.is_file(): continue
        suf = p.suffix.lower()
        try:
            if suf in {".txt", ".md"}:
                text = p.read_text(encoding="utf-8", errors="ignore")
                docs.append(Document(page_content=text, metadata={"source": str(p)}))
            elif suf == ".csv":
                df = pd.read_csv(p, nrows=max_rows)
                docs.append(Document(page_content=df.to_string(), metadata={"source": str(p)}))
            elif suf in {".xls", ".xlsx", ".ods"}:
                dfs = pd.read_excel(p, sheet_name=None)
                for sheet, df in dfs.items():
                    docs.append(Document(page_content=df.head(max_rows).to_string(),
                                         metadata={"source": f"{p}::{sheet}"}))
            elif suf == ".pdf":
                try:
                    from pypdf import PdfReader
                    reader = PdfReader(str(p))
                    text = "\n".join([pg.extract_text() or "" for pg in reader.pages])
                    docs.append(Document(page_content=text, metadata={"source": str(p)}))
                except Exception:
                    st.warning(f"Skipping PDF (pypdf missing): {p}")
            elif suf == ".docx":
                try:
                    from docx import Document as DocxDoc
                    d = DocxDoc(str(p))
                    text = "\n".join([para.text for para in d.paragraphs if para.text.strip()])
                    docs.append(Document(page_content=text, metadata={"source": str(p)}))
                except Exception:
                    st.warning(f"Skipping DOCX (python-docx missing): {p}")
        except Exception as e:
            st.warning(f"Skipping {p.name}: {e}")
    return docs

def load_databases_as_docs(db_glob: str, max_rows: int = 2000) -> List[Document]:
    docs: List[Document] = []
    for p in [Path(x) for x in glob.glob(db_glob)]:
        try:
            conn = sqlite3.connect(str(p), check_same_thread=False)
        except Exception as e:
            st.warning(f"Could not open DB {p.name}: {e}")
            continue
        try:
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()]
        except Exception:
            tables = []
        for t in tables:
            schema = pd.read_sql_query(f"PRAGMA table_info('{t}')", conn)
            schema_txt = schema.to_string()
            try:
                df = pd.read_sql_query(f"SELECT * FROM '{t}' LIMIT {max_rows}", conn)
                text = f"# DB: {p.name}\n# Table: {t}\nSchema:\n{schema_txt}\n\n{df.to_string(index=False)}"
            except Exception as e:
                text = f"# DB: {p.name}\n# Table: {t}\nSchema:\n{schema_txt}\n\n(No rows: {e})"
            docs.append(Document(page_content=text, metadata={"source": f"{p.name}/{t}"}))
        conn.close()
    return docs

# ----------------------------------
# Vector store (persisted) — smaller chunks for speed
# ----------------------------------
def build_vectorstore(all_docs: List[Document], emb_model: str, persist_dir: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,    # smaller for faster retrieval
        chunk_overlap=80   # modest overlap
    )
    chunks = splitter.split_documents(all_docs)
    st.info(f"✂️  Indexed {len(chunks)} chunks.")
    embeddings = OllamaEmbeddings(model=emb_model)
    vs = Chroma.from_documents(
        chunks, embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir
    )
    vs.persist()
    return vs

def reopen_vectorstore(emb_model: str, persist_dir: str):
    embeddings = OllamaEmbeddings(model=emb_model)
    return Chroma(collection_name=COLLECTION_NAME,
                  persist_directory=persist_dir,
                  embedding_function=embeddings)

# ---------- Persistence helpers (manifest + fingerprint) ----------
def folder_fingerprint(paths: list[str]) -> str:
    """Simple fingerprint of sources (mtime + size) to detect changes quickly."""
    parts = []
    for p in paths:
        try:
            stat = os.stat(p)
            parts.append(f"{p}|{int(stat.st_mtime)}|{stat.st_size}")
        except OSError:
            parts.append(f"{p}|missing")
    return hashlib.md5("|".join(parts).encode()).hexdigest()

def scan_sources(doc_folder: str, db_glob: str) -> list[str]:
    files = []
    # docs
    if doc_folder and os.path.isdir(doc_folder):
        for root, _, fnames in os.walk(doc_folder):
            for f in fnames:
                if f.lower().endswith((".txt",".md",".csv",".xls",".xlsx",".ods",".pdf",".docx")):
                    files.append(os.path.join(root, f))
    # dbs
    files.extend(glob.glob(db_glob))
    return files

def get_vectorstore_or_build(emb_model: str, persist_dir: str, build_fn, doc_folder: str, db_glob: str, force: bool = False):
    """Reopen persisted index if present; rebuild only if forced or sources changed."""
    manifest_path = os.path.join(persist_dir, "manifest.json")
    os.makedirs(persist_dir, exist_ok=True)

    files = scan_sources(doc_folder, db_glob)
    fp_now = folder_fingerprint(files)

    can_reuse = False
    if os.path.exists(manifest_path) and not force:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                mani = json.load(f)
            if mani.get("fingerprint") == fp_now and mani.get("emb_model") == emb_model:
                can_reuse = True
        except Exception:
            pass

    if can_reuse:
        vs = reopen_vectorstore(emb_model, persist_dir)
        return vs, False  # reused

    # else (re)build
    vs = build_fn()
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({
            "fingerprint": fp_now,
            "emb_model": emb_model,
            "created_at": int(time.time()),
            "doc_folder": doc_folder,
            "db_glob": db_glob
        }, f, indent=2)
    return vs, True

def build_chain(llm_model: str, vs: Chroma, llm_opts: dict | None = None, k: int = 3):
    retriever = vs.as_retriever(
        search_type="mmr",                         # diversified
        search_kwargs={"k": k, "fetch_k": 20, "lambda_mult": 0.5}
    )
    llm = OllamaLLM(model=llm_model, **(llm_opts or {}))
    prompt = PromptTemplate.from_template(
        """You are a factual assistant. Use ONLY the context to answer.
Write concise sentences and explain numbers with units and scope.
If unknown from the context, say "I don't know".

Context:
{context}

Question: {question}
Answer:"""
    )
    return RetrievalQA.from_chain_type(
        llm=llm, retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )

# ----------------------------------
# Simple SQL aggregator
# ----------------------------------
AGG_MAP = {"avg":"AVG","average":"AVG","mean":"AVG",
           "min":"MIN","minimum":"MIN",
           "max":"MAX","maximum":"MAX",
           "sum":"SUM","total":"SUM",
           "count":"COUNT","rows":"COUNT"}

def is_numeric_decl(decl: Optional[str]) -> bool:
    if not decl: return False
    U = decl.upper()
    return any(k in U for k in ("INT","REAL","NUM","DEC","FLOAT","DOUBLE"))

def build_db_catalog(db_glob: str) -> Dict[str, Dict[str, Dict[str, str]]]:
    catalog: Dict[str, Dict[str, Dict[str, str]]] = {}
    for p in [Path(x) for x in glob.glob(db_glob)]:
        try:
            conn = sqlite3.connect(str(p), check_same_thread=False)
        except Exception:
            continue
        try:
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()]
        except Exception:
            tables = []
        entry: Dict[str, Dict[str,str]] = {}
        for t in tables:
            try:
                pragma = pd.read_sql_query(f"PRAGMA table_info('{t}')", conn)
                cols = {str(row["name"]): (str(row["type"]) if pd.notna(row["type"]) else "") for _, row in pragma.iterrows()}
            except Exception:
                cols = {}
            entry[t] = cols
        catalog[p.name] = entry
        conn.close()
    return catalog

def detect_agg(q: str) -> Optional[str]:
    for k,v in AGG_MAP.items():
        if re.search(rf"\b{k}\b", q.lower()): return v
    return None

def parse_table_column(q: str) -> Tuple[Optional[str], Optional[str]]:
    m = re.search(r"([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)", q)
    if m: return m.group(1), m.group(2)
    toks = re.findall(r"[A-Za-z0-9_]+", q)
    for tok in reversed(toks):
        if tok.lower() not in AGG_MAP and not tok.isdigit():
            return None, tok
    return None, None

def _infer_unit(column: str) -> Optional[str]:
    c = (column or "").lower()
    if any(k in c for k in ["price","band_d","amount","cost","value_gbp"]): return "£"
    if any(k in c for k in ["percent","pct","ratio","share"]): return "%"
    if any(k in c for k in ["speed","mbps"]): return "Mbps"
    if any(k in c for k in ["dwellings","households","properties","count","number"]): return ""
    return None

def _format_number(v: Any) -> str:
    try: f = float(v)
    except Exception: return str(v)
    if abs(f) >= 1_000_000: return f"{f/1_000_000:.2f}M"
    if abs(f) >= 1_000:     return f"{f:,.0f}"
    return f"{f:,.3f}"

def _verbalize(agg_sql: str, table: str, column: str, value) -> str:
    unit = _infer_unit(column) or ""
    vtxt = _format_number(value)
    if unit and unit != "%": vtxt = unit + vtxt
    if unit == "%" and not vtxt.endswith("%"): vtxt = f"{vtxt}%"
    friendly = {"AVG":"average","MIN":"minimum","MAX":"maximum","SUM":"total","COUNT":"row count"}.get(agg_sql, agg_sql)
    return f"The {friendly} of **{table}.{column}** is **{vtxt}** (computed directly from the database)."

def try_sql_aggregation(question: str, db_glob: str, catalog: Dict[str, Dict[str, Dict[str, str]]]) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[float]]:
    agg = detect_agg(question)
    if not agg: return None, None, None, None
    hinted_table, hinted_col = parse_table_column(question)

    for p in [Path(x) for x in glob.glob(db_glob)]:
        try: conn = sqlite3.connect(str(p), check_same_thread=False)
        except Exception: continue

        tables = catalog.get(p.name, {})
        candidates: List[Tuple[str,str]] = []

        if hinted_table and hinted_table in tables and hinted_col and hinted_col in tables[hinted_table]:
            candidates.append((hinted_table, hinted_col))
        else:
            if hinted_col:
                for t, cols in tables.items():
                    for c in cols.keys():
                        if hinted_col.lower() in c.lower():
                            candidates.append((t,c))
            if not candidates:
                for t, cols in tables.items():
                    for c, decl in cols.items():
                        if agg == "COUNT" or is_numeric_decl(decl):
                            candidates.append((t,c)); break
                    if candidates: break

        best = None
        for (t,c) in candidates:
            try:
                sql = f"SELECT {('COUNT' if agg=='COUNT' else agg)}([{c}]) FROM '{t}'"
                (val,) = conn.execute(sql).fetchone()
                if val is not None:
                    best = (p.name, t, c, float(val)); break
            except Exception:
                continue
        conn.close()
        if best: return best
    return None, None, None, None

# ----------------------------------
# Sidebar speed controls & index
# ----------------------------------
st.sidebar.header("Settings (Speed + Persistence)")
LLM = st.sidebar.text_input("LLM model", value=LLM_DEFAULT, help="e.g., mistral, mixtral")
EMB = st.sidebar.text_input("Embedding model", value=EMB_DEFAULT, help="e.g., nomic-embed-text, mxbai-embed-large")
DOCS_DIR = st.sidebar.text_input("Docs folder", value=DOCS_DIR_DEFAULT)
DB_GLOB = st.sidebar.text_input("DB glob", value=DB_GLOB_DEFAULT)
PERSIST_DIR = st.sidebar.text_input("Chroma persist dir", value=PERSIST_DIR_DEFAULT)

# Speed knobs
k = st.sidebar.number_input("Retriever k", min_value=1, max_value=10, value=3, step=1, help="Fewer docs = faster")
num_predict = st.sidebar.number_input("LLM max tokens", min_value=64, max_value=1024, value=256, step=64)
temperature = st.sidebar.slider("LLM temperature", 0.0, 1.0, 0.2, 0.05)

MAX_ROWS = st.sidebar.number_input("Max rows per table/file", min_value=500, max_value=100000, value=2000, step=500)

force_click = st.sidebar.button("♻️ Force rebuild index this run")
if st.sidebar.button("🔧 Check Ollama"):
    ensure_ollama_and_models(LLM, EMB)
    st.sidebar.success("Ollama reachable and models available.")
if st.sidebar.button("🔥 Warm-up model"):
    ensure_ollama_and_models(LLM, EMB)
    _ = OllamaLLM(model=LLM, temperature=0.2, num_predict=8)("ok")
    st.sidebar.success("Warmed up!")

# Build or reopen vector store
ensure_ollama_and_models(LLM, EMB)

def _build_vs():
    with st.spinner("Loading databases and documents…"):
        db_docs = load_databases_as_docs(DB_GLOB, max_rows=MAX_ROWS)
        fold_docs = load_documents_from_folder(Path(DOCS_DIR), max_rows=MAX_ROWS)
        all_docs = db_docs + fold_docs
        st.write(f"Loaded {len(fold_docs)} docs from folder; {len(db_docs)} DB chunks.")
        if not all_docs:
            st.error("No content found to index. Check your paths."); st.stop()
    with st.spinner("Embedding & building vector store… (first time may take a while)"):
        return build_vectorstore(all_docs, EMB, PERSIST_DIR)

vs, rebuilt = get_vectorstore_or_build(
    emb_model=EMB,
    persist_dir=PERSIST_DIR,
    build_fn=_build_vs,
    doc_folder=DOCS_DIR,
    db_glob=DB_GLOB,
    force=FORCE_REBUILD or force_click
)
st.session_state["rag_vs_ready"] = True
st.session_state.setdefault("catalog", build_db_catalog(DB_GLOB))
if rebuilt:
    st.success("✅ Vector store rebuilt and cached.")
else:
    st.info("♻️ Reused cached vector store (no re-embedding).")

# ----------------------------------
# Chat UI
# ----------------------------------
st.title("Homelens: RAG Hub Chat.")
st.caption("Ask about your databases and documents. Uses SQL aggregation when possible, then RAG with MMR retriever and capped LLM output. Index persists across refresh; rebuild only on demand.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me about your data — e.g., *What is the average Band D?*, *Tell me about Oxford City*, or *Summarise the latest PDF.*"}
    ]

# Render history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if not st.session_state.get("rag_vs_ready", False):
    st.info("Build or load the vector store first from the sidebar.")
user_q = st.chat_input("Type your question…", disabled=not st.session_state.get("rag_vs_ready", False))

if user_q:
    st.session_state.messages.append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    # Try SQL aggregator first
    sql_section = ""
    catalog = st.session_state.get("catalog") or build_db_catalog(DB_GLOB)
    st.session_state["catalog"] = catalog

    with st.spinner("Checking database for direct numeric answer…"):
        db_name, table, column, value = try_sql_aggregation(user_q, DB_GLOB, catalog)
        if db_name and table and column and value is not None:
            agg = detect_agg(user_q) or "VALUE"
            sql_section = f"**Direct DB result:** {_verbalize(agg, table, column, value)}\n\n_Source: {db_name} / {table}.{column}_"

    # Fast LLM options
    FAST_LLM_OPTS = {
        "temperature": float(temperature),
        "num_predict": int(num_predict),
        "num_ctx": 2048,
    }

    # Run RAG
    with st.spinner("Retrieving context and generating answer…"):
        chain = build_chain(LLM, vs, llm_opts=FAST_LLM_OPTS, k=int(k))
        res = chain({"query": user_q})
        rag_answer = (res.get("result") or "").strip() or "I don't know."

    # Build assistant reply
    full_reply = ""
    if sql_section:
        full_reply += sql_section + "\n\n---\n\n"
    full_reply += f"**RAG answer:**\n{rag_answer}"

    with st.chat_message("assistant"):
        st.markdown(full_reply)
        srcs = res.get("source_documents", []) or []
        if srcs:
            with st.expander("Sources"):
                for i, d in enumerate(srcs, 1):
                    src = d.metadata.get("source", "(in-memory)")
                    prev = (d.page_content or "")[:220].replace("\n"," ")
                    st.markdown(f"**{i}.** `{src}` — {prev}…")

    st.session_state.messages.append({"role": "assistant", "content": full_reply})

# Footer
st.caption("Local, private RAG • Ollama + Chroma + LangChain • Optimized for speed and persistence")
