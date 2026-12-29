"""Better Call Advoca! — Clean ChatGPT-style Indian Law Assistant."""

from __future__ import annotations

import html

import streamlit as st

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DISCLAIMER_TEXT,
    IFSC_DATASET_PATH,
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
    initial_sidebar_state="auto",
)

# --- Minimal ChatGPT-inspired styling (accent #1475bf) ---
st.markdown(
    """
    <style>
    /* Clean centered reading column like ChatGPT */
    .block-container {
        max-width: 780px;
        padding-top: 2rem;
        padding-bottom: 5rem;
        margin: 0 auto;
    }

    /* Subtle clean header chrome */
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(0, 0, 0, 0.08);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
        padding-bottom: 1.25rem;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.75rem;
    }
    .sidebar-brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1475bf;
        margin: 0;
        line-height: 1.2;
    }
    .sidebar-brand-sub {
        font-size: 0.72rem;
        color: #6b7280;
        margin: 0;
    }

    /* Centered empty-state welcome hero */
    .hero-wrap {
        text-align: center;
        margin-top: 12vh;
        margin-bottom: 2rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        margin: 0.6rem 0 0.35rem 0;
        color: #111827;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #6b7280;
        margin: 0;
    }

    /* Suggestion cards */
    div[data-testid="stButton"] > button {
        border-radius: 14px;
        border: 1px solid rgba(17, 24, 39, 0.12);
        padding: 0.65rem 0.9rem;
        font-size: 0.88rem;
        font-weight: 450;
        text-align: left;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    div[data-testid="stButton"] > button:hover {
        border-color: #1475bf;
        color: #1475bf;
    }

    /* ChatGPT-like message bubbles */
    div[data-testid="stChatMessage"] {
        padding: 0.6rem 0.25rem;
        background: transparent;
    }
    div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background-color: #f3f6fa;
        border-radius: 18px;
        padding: 0.75rem 1rem;
        margin-left: 12%;
        margin-top: 0.75rem;
        margin-bottom: 0.5rem;
    }

    /* Rounded ChatGPT-like bottom input */
    div[data-testid="stChatInput"] > div {
        border-radius: 24px !important;
        border: 1px solid rgba(17, 24, 39, 0.18) !important;
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.05) !important;
    }
    div[data-testid="stChatInput"] > div:focus-within {
        border-color: #1475bf !important;
        box-shadow: 0 0 0 2px rgba(20, 117, 191, 0.18) !important;
    }

    /* Subtle disclaimer & footer */
    .chat-disclaimer {
        text-align: center;
        font-size: 0.74rem;
        color: #6b7280;
        margin-top: 0.6rem;
    }
    .powered-by {
        text-align: center;
        color: #1475bf;
        font-weight: 600;
        font-size: 0.78rem;
        margin-top: 1.5rem;
    }

    /* Clean subtle sources expander */
    div[data-testid="stExpander"] {
        border-radius: 12px;
        border: 1px solid rgba(17, 24, 39, 0.09);
        margin-top: 0.4rem;
    }

    /* Hide Streamlit footer & clutter */
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_QUESTIONS = [
    "IPC 140 punishment?",
    "Summarize Article 21",
    "Cheque bounce (Sec 138)",
    "IBC 2016 objectives",
]

# Fixed clean defaults (no cluttered sidebar sliders)
DEFAULT_TOP_K = 5
DEFAULT_TEMPERATURE = 0.2


@st.cache_resource(show_spinner="Loading legal assistant...")
def load_retriever() -> LegalRetriever:
    chunks = ensure_chunks()
    return LegalRetriever(chunks)


def render_sources(sources: list[RetrievalResult]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for idx, item in enumerate(sources, start=1):
            c = item.chunk
            st.markdown(f"**[S{idx}] {c.title}** — `{c.section}`")
            snippet = c.text[:750] + ("…" if len(c.text) > 750 else "")
            st.caption(snippet)
            if idx < len(sources):
                st.divider()


retriever = load_retriever()
configured_api_key = get_secret("GEMINI_API_KEY")
configured_model = get_secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
configured_emb_model = get_secret("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "view" not in st.session_state:
    st.session_state["view"] = "Legal Assistant"

# --- Minimal ChatGPT-style Sidebar ---
with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=165)
    else:
        st.markdown(
            "<div class='sidebar-brand-title'>Better Call Advoca!</div>"
            "<div class='sidebar-brand-sub'>Indian Law AI Assistant</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    if st.button("＋ New chat", use_container_width=True, type="primary"):
        st.session_state["messages"] = []
        st.session_state["view"] = "Legal Assistant"
        st.rerun()

    st.write("")
    active_view = st.radio(
        "Navigation",
        options=["Legal Assistant", "Bank IFSC Lookup"],
        index=0 if st.session_state["view"] == "Legal Assistant" else 1,
        label_visibility="collapsed",
    )
    st.session_state["view"] = active_view

    # Show recent user questions like a lightweight ChatGPT history list
    user_questions = [
        m["content"] for m in st.session_state["messages"] if m.get("role") == "user"
    ]
    if user_questions:
        st.divider()
        st.caption("Today")
        for q in reversed(user_questions[-8:]):
            label = q if len(q) <= 38 else q[:36].rstrip() + "…"
            st.markdown(
                f"<div style='font-size:0.84rem;color:#374151;padding:0.2rem 0.1rem;'>"
                f"{html.escape(label)}</div>",
                unsafe_allow_html=True,
            )

    if not configured_api_key:
        st.divider()
        st.warning(
            "Add `GEMINI_API_KEY` in Streamlit Cloud **Settings → Secrets** "
            "(or local `.env`) to enable answers."
        )

    st.markdown(
        "<div class='powered-by'>⚡ Powered by Galácticos</div>",
        unsafe_allow_html=True,
    )

# --- Main View 1: ChatGPT-style Legal Chat ---
if st.session_state["view"] == "Legal Assistant":
    typed_prompt = st.chat_input("Message Better Call Advoca...")
    prompt = st.session_state.pop("pending_prompt", None) or typed_prompt

    if not st.session_state["messages"] and not prompt:
        st.markdown("<div style='height:8vh;'></div>", unsafe_allow_html=True)
        if LOGO_PATH.exists():
            _, c_mid, _ = st.columns([0.36, 0.28, 0.36])
            with c_mid:
                st.image(str(LOGO_PATH), use_container_width=True)
        st.markdown(
            "<h1 style='text-align:center;font-weight:600;font-size:1.85rem;"
            "letter-spacing:-0.02em;margin:0.35rem 0 0.25rem 0;'>"
            "How can I help with Indian law today?</h1>"
            "<p style='text-align:center;color:#6b7280;font-size:0.93rem;"
            "margin:0 0 1.5rem 0;'>Ask about IPC sections, Constitutional Articles, "
            "acts, or Supreme Court judgments.</p>",
            unsafe_allow_html=True,
        )
        grid_cols = st.columns(2)
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            if grid_cols[idx % 2].button(
                sample, key=f"sample_{idx}", use_container_width=True
            ):
                st.session_state["pending_prompt"] = sample
                st.rerun()
        st.markdown(
            f"<div class='chat-disclaimer'>{DISCLAIMER_TEXT}</div>",
            unsafe_allow_html=True,
        )
    else:
        for msg in st.session_state["messages"]:
            avatar = "⚖️" if msg["role"] == "assistant" else None
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    render_sources(msg["sources"])

    if prompt:
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"]
        ]
        st.session_state["messages"].append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("Searching Indian legal corpus..."):
            retrieved = retriever.search(
                query=prompt,
                top_k=DEFAULT_TOP_K,
                categories=None,
                api_key=configured_api_key,
                use_semantic=retriever.has_semantic_index,
                embedding_model=configured_emb_model,
            )

        with st.chat_message("assistant", avatar="⚖️"):
            try:
                answer = st.write_stream(
                    stream_gemini_response(
                        question=prompt,
                        results=retrieved,
                        history=prior_history,
                        api_key=configured_api_key,
                        model=configured_model,
                        temperature=DEFAULT_TEMPERATURE,
                    )
                )
            except Exception as exc:
                answer = f"Something went wrong generating a response: {exc}"
                st.error(answer)
            render_sources(retrieved)

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": str(answer),
                "sources": retrieved,
            }
        )
        st.rerun()

# --- Main View 2: Clean Bank IFSC Lookup ---
else:
    st.markdown(
        "<h2 style='font-weight:600;margin-bottom:0.2rem;'>Bank IFSC Lookup</h2>"
        "<p style='color:#6b7280;font-size:0.92rem;margin-bottom:1.25rem;'>"
        "Search Indian bank branches by IFSC code, bank name, branch, city, or state.</p>",
        unsafe_allow_html=True,
    )
    if not IFSC_DATASET_PATH.exists():
        st.info("IFSC directory data is not available in this deployment.")
    else:
        ifsc_query = st.text_input(
            "Search banks",
            placeholder="e.g., SBIN0000300 or Mumbai Fort HDFC",
            label_visibility="collapsed",
        )
        if ifsc_query:
            rows = search_ifsc(ifsc_query, limit=25)
            if rows:
                st.caption(f"Showing {len(rows)} matching branch(es).")
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.info("No matching bank branches found.")
