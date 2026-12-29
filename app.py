"""Better Call Advoca! — Streamlit Community Cloud Legal Assistant."""

from __future__ import annotations

import streamlit as st

from src.config import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DISCLAIMER_TEXT,
    IFSC_DATASET_PATH,
    LEGAL_CATEGORIES,
    LOGO_PATH,
    get_secret,
)
from src.gemini_client import stream_gemini_response
from src.ifsc_lookup import search_ifsc
from src.ingest import ensure_chunks
from src.retriever import LegalRetriever, RetrievalResult

PAGE_ICON = str(LOGO_PATH) if LOGO_PATH.exists() else "⚖️"

st.set_page_config(
    page_title="Better Call Advoca!",
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Brand styling (#1475bf accent) ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #1475bf;
    }
    .brand-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        background-color: rgba(20, 117, 191, 0.12);
        color: #1475bf;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .powered-by {
        text-align: center;
        color: #1475bf;
        font-weight: 700;
        font-size: 0.9rem;
    }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_QUESTIONS = [
    "What is the punishment for impersonating a soldier under IPC 140?",
    "Summarize Article 21 of the Constitution of India.",
    "What are the consequences of cheque dishonour under the Negotiable Instruments Act?",
    "What are the main objectives of the Insolvency and Bankruptcy Code, 2016?",
]


@st.cache_resource(show_spinner="Loading Indian legal knowledge base...")
def load_retriever() -> LegalRetriever:
    chunks = ensure_chunks()
    return LegalRetriever(chunks)


def render_sources(sources: list[RetrievalResult]) -> None:
    if not sources:
        return
    with st.expander(f"Sources & Citations ({len(sources)})", expanded=False):
        for idx, item in enumerate(sources, start=1):
            c = item.chunk
            st.markdown(
                f"**[S{idx}] {c.title}** — `{c.section}`  \n"
                f"*Category:* {c.category} · *File:* `{c.source_file}` · "
                f"*Retrieval:* {item.method} (`{item.score:.4f}`)"
            )
            snippet = c.text[:900] + ("…" if len(c.text) > 900 else "")
            st.caption(snippet)
            if idx < len(sources):
                st.divider()


retriever = load_retriever()
configured_api_key = get_secret("GEMINI_API_KEY")
configured_model = get_secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
configured_emb_model = get_secret("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

# --- Sidebar ---
with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    st.title("Better Call Advoca!")
    st.caption(f"Indian Law AI Assistant  \n⚠️ *{DISCLAIMER_TEXT}*")

    st.divider()
    st.subheader("Search & Model")

    model_options = list(dict.fromkeys([configured_model, *AVAILABLE_GEMINI_MODELS]))
    selected_model = st.selectbox("Gemini model", options=model_options, index=0)

    selected_categories = st.multiselect(
        "Filter legal categories",
        options=LEGAL_CATEGORIES,
        default=[],
        help="Leave empty to search across all Acts, Constitution, IPC, and Case Law.",
    )

    top_k = st.slider("Sources to retrieve", min_value=2, max_value=8, value=5)
    temperature = st.slider("Response creativity", min_value=0.0, max_value=0.8, value=0.2, step=0.05)

    use_semantic = False
    if retriever.has_semantic_index and configured_api_key:
        use_semantic = st.toggle(
            "Hybrid semantic search",
            value=True,
            help="Fuses BM25 lexical matching with Gemini embeddings via RRF.",
        )

    st.divider()
    st.subheader("Knowledge Base")
    mode_label = "Hybrid (BM25 + Gemini)" if retriever.has_semantic_index else "BM25 Lexical"
    st.metric("Indexed legal chunks", f"{len(retriever.chunks):,}")
    st.caption(f"Retrieval mode: **{mode_label}**")

    if not configured_api_key:
        st.warning(
            "No `GEMINI_API_KEY` found. Add it in Streamlit Cloud **Secrets** "
            "or a local `.env` file to generate answers."
        )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    st.divider()
    st.markdown("<div class='powered-by'>⚡ Powered by Galácticos</div>", unsafe_allow_html=True)

# --- Main Header ---
header_col1, header_col2 = st.columns([0.11, 0.89], vertical_alignment="center")
with header_col1:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=72)
with header_col2:
    st.markdown("<span class='brand-badge'>Indian Law RAG Assistant</span>", unsafe_allow_html=True)
    st.title("Better Call Advoca!")

tab_chat, tab_ifsc = st.tabs(["Legal Assistant", "Bank IFSC Lookup"])

# --- Tab 1: Legal Assistant Chat ---
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if not st.session_state["messages"]:
        st.markdown("Ask a question about Indian statutes, IPC sections, Constitutional articles, or Supreme Court judgments:")
        btn_cols = st.columns(2)
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            if btn_cols[idx % 2].button(sample, key=f"sample_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = sample
                st.rerun()

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])

    typed_prompt = st.chat_input("Ask your legal question (e.g., IPC 420, Article 21, cheque bounce)...")
    prompt = st.session_state.pop("pending_prompt", None) or typed_prompt

    if prompt:
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"]
        ]
        st.session_state["messages"].append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("Searching legal corpus..."):
            retrieved = retriever.search(
                query=prompt,
                top_k=top_k,
                categories=selected_categories or None,
                api_key=configured_api_key,
                use_semantic=use_semantic,
                embedding_model=configured_emb_model,
            )

        with st.chat_message("assistant"):
            answer = st.write_stream(
                stream_gemini_response(
                    question=prompt,
                    results=retrieved,
                    history=prior_history,
                    api_key=configured_api_key,
                    model=selected_model,
                    temperature=temperature,
                )
            )
            render_sources(retrieved)

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": str(answer),
                "sources": retrieved,
            }
        )

# --- Tab 2: Lightweight Bank IFSC Lookup ---
with tab_ifsc:
    st.subheader("Bank Branch & IFSC Directory")
    st.caption(
        "Stream-searched directly from `data/bank_ifsc.tsv.gz` on demand so it "
        "stays out of the legal RAG index and keeps memory usage low."
    )
    if not IFSC_DATASET_PATH.exists():
        st.info("`data/bank_ifsc.tsv.gz` is not present in this deployment.")
    else:
        ifsc_query = st.text_input(
            "Search by IFSC code, bank name, branch, city, or state",
            placeholder="e.g., SBIN0000300 or Mumbai Fort HDFC",
        )
        if ifsc_query:
            rows = search_ifsc(ifsc_query, limit=25)
            if rows:
                st.success(f"Showing {len(rows)} matching branch(es).")
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.warning("No matching bank branches found.")
