"""Central configuration and metadata catalog for Better Call Advoca."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Resolve paths relative to project root regardless of current working directory
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
DATA_DIR = ROOT_DIR / "data"
CHUNKS_FILE = DATA_DIR / "chunks.jsonl.gz"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npz"
LOGO_PATH = ROOT_DIR / "logo.png"

# Load local .env if present (Streamlit Cloud uses st.secrets instead)
load_dotenv(ROOT_DIR / ".env")

DEFAULT_GEMINI_MODEL = "gemini-flash-lite-latest"
FALLBACK_GEMINI_MODEL = "gemini-3.1-flash-lite"
AVAILABLE_GEMINI_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIM = 768

DISCLAIMER_TEXT = (
    "Advoca is an AI legal information assistant and is not a substitute for "
    "qualified legal counsel."
)


@dataclass(frozen=True)
class DatasetSpec:
    filename: str
    title: str
    category: str
    parser: str  # "json_faq" | "tsv_ipc" | "tsv_cases" | "tsv_constitution" | "bare_act"


# Core Indian legal knowledge base (excludes noisy numeric/IFSC tables from RAG)
LEGAL_DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec("Constitution_Of_India.txt", "Constitution of India", "Constitution", "tsv_constitution"),
    DatasetSpec("ipc.txt", "Indian Penal Code (IPC)", "Criminal Law", "tsv_ipc"),
    DatasetSpec("cpc.txt", "Code of Civil Procedure, 1908", "Civil Procedure", "bare_act"),
    DatasetSpec("A187209.txt", "Indian Contract Act, 1872", "Contract & Commercial", "bare_act"),
    DatasetSpec("negotiable_instruments_act,_1881.txt", "Negotiable Instruments Act, 1881", "Banking & Finance", "bare_act"),
    DatasetSpec("a1934-2.txt", "Reserve Bank of India Act, 1934", "Banking & Finance", "bare_act"),
    DatasetSpec("A194910.txt", "Banking Regulation Act, 1949", "Banking & Finance", "bare_act"),
    DatasetSpec("A1955-25.txt", "Hindu Marriage Act, 1955", "Family Law", "bare_act"),
    DatasetSpec("ep_act_1986.txt", "Environment (Protection) Act, 1986", "Environmental Law", "bare_act"),
    DatasetSpec("A1999_42.txt", "Foreign Exchange Management Act, 1999", "Banking & Finance", "bare_act"),
    DatasetSpec("it_act_2000_updated.txt", "Information Technology Act, 2000", "Cyber & IT Law", "bare_act"),
    DatasetSpec("A2002-54.txt", "SARFAESI Act, 2002", "Banking & Finance", "bare_act"),
    DatasetSpec("A2003-15.txt", "FRBM Act, 2003", "Banking & Finance", "bare_act"),
    DatasetSpec("a2007-51.txt", "Payment and Settlement Systems Act, 2007", "Banking & Finance", "bare_act"),
    DatasetSpec("A2013-18.txt", "Companies Act, 2013", "Corporate Law", "bare_act"),
    DatasetSpec("A2016-31.txt", "Insolvency and Bankruptcy Code, 2016", "Corporate Law", "bare_act"),
    DatasetSpec("cases.txt", "Supreme Court Case Summaries", "Case Law", "tsv_cases"),
    DatasetSpec("faq.txt", "Case Law Q&A", "Case Law", "json_faq"),
)

LEGAL_CATEGORIES: list[str] = sorted({spec.category for spec in LEGAL_DATASETS})

# Compressed IFSC reference kept out of RAG so it doesn't pollute legal retrieval
IFSC_DATASET_PATH = DATA_DIR / "bank_ifsc.tsv.gz"


def get_secret(key: str, default: str = "") -> str:
    """Read a config value from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st

        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None:
                return str(val).strip()
    except Exception:
        # Outside a running Streamlit context or no secrets.toml present
        pass
    return os.getenv(key, default).strip()
