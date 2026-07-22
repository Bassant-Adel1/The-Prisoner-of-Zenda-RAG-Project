"""
streamlit_app.py

Zenda Scholar -- a study assistant for "The Prisoner of Zenda" that answers
plot/character questions using retrieval-augmented generation over the novel's
22 chapters, and shows the exact chapter(s) each answer was grounded in.

Run locally:
    streamlit run streamlit_app.py
"""

import importlib

import streamlit as st

# Import the numbered pipeline modules -- their names start with a digit, so
# they cannot be imported with a plain `import 06_retrieve_context` statement.
retrieve_module = importlib.import_module("06_retrieve_context")
rag = importlib.import_module("07_prompting")  # prompting + LLM call step

# --- Load API credentials: .env locally, Streamlit secrets when deployed ---
try:
    if not rag.OPENROUTER_API_KEY:
        rag.OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", "")
        rag.OPENROUTER_MODEL = st.secrets.get("OPENROUTER_MODEL", rag.OPENROUTER_MODEL)
except Exception:
    pass

st.set_page_config(page_title="Zenda Scholar", page_icon="👑", layout="centered")

# ---------------------------------------------------------------------------
# Theme: a "royal Ruritania" palette -- deep burgundy + gold, book-like serif
# headings. Native widget colors (sliders, focus rings, etc.) come from
# .streamlit/config.toml; this CSS covers everything Streamlit doesn't theme.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    :root {
        --zenda-maroon: #6e1e3c;
        --zenda-maroon-dark: #4d1329;
        --zenda-gold: #c9a227;
        --zenda-cream: #faf6ef;
        --zenda-sidebar-bg: #f5e6ea;
    }

    .stApp { background-color: var(--zenda-cream); }

    .zenda-hero {
        background: linear-gradient(135deg, var(--zenda-maroon) 0%, var(--zenda-maroon-dark) 100%);
        border-radius: 16px;
        padding: 2rem 2rem 1.6rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 18px rgba(110, 30, 60, 0.25);
    }
    .zenda-hero h1 {
        font-family: 'Playfair Display', serif;
        color: white;
        font-size: 2.2rem;
        margin: 0 0 0.3rem 0;
    }
    .zenda-hero p {
        color: #f0d9e2;
        font-size: 0.98rem;
        margin: 0;
    }
    .zenda-hero .zenda-tag {
        display: inline-block;
        background: rgba(255,255,255,0.12);
        color: var(--zenda-gold);
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.7rem;
    }

    .stButton>button[kind="primary"] {
        background-color: var(--zenda-maroon);
        border: none;
    }
    .stButton>button[kind="primary"]:hover { background-color: var(--zenda-maroon-dark); }

    .zenda-chip button {
        background-color: white !important;
        color: var(--zenda-maroon) !important;
        border: 1px solid #e3cfd8 !important;
        border-radius: 999px !important;
        font-size: 0.82rem !important;
        padding: 0.25rem 0.9rem !important;
    }
    .zenda-chip button:hover { border-color: var(--zenda-maroon) !important; }

    .zenda-answer-card {
        background: white;
        border-left: 5px solid var(--zenda-gold);
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .zenda-answer-card h4 {
        font-family: 'Playfair Display', serif;
        color: var(--zenda-maroon);
        margin-top: 0;
    }

    .zenda-footer {
        text-align: center;
        color: #9c8f96;
        font-size: 0.78rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #e9e1e5;
    }

    /* --- Sidebar: card-style sections in the same palette --- */
    [data-testid="stSidebar"] { background-color: var(--zenda-sidebar-bg); }
    [data-testid="stSidebar"] hr { border-color: #e2c9d1; margin: 1rem 0; }

    .zenda-sidebar-card {
        background: white;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 4px rgba(110, 30, 60, 0.08);
    }
    .zenda-sidebar-card h4 {
        font-family: 'Playfair Display', serif;
        color: var(--zenda-maroon);
        font-size: 1rem;
        margin: 0 0 0.6rem 0;
    }
    .zenda-sidebar-card p, .zenda-sidebar-card code {
        color: #5c4550;
        font-size: 0.85rem;
    }
    .zenda-sidebar-title {
        font-family: 'Playfair Display', serif;
        color: var(--zenda-maroon);
        font-size: 1.15rem;
        margin-bottom: 0.1rem;
    }
    .zenda-sidebar-subtitle {
        color: #8a6b76;
        font-size: 0.82rem;
        margin-bottom: 0.5rem;
    }

    /* Slider labels/value bubbles in the sidebar, tinted to match */
    [data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
    [data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] {
        color: #a3899140;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="zenda-hero">
        <div class="zenda-tag">Thanaweya Amma &middot; English Literature</div>
        <h1>👑 Zenda Scholar</h1>
        <p>Ask a plot or character question about <em>The Prisoner of Zenda</em> in your own words.
        Every answer is grounded in the novel's own chapters, with sources cited.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not rag.OPENROUTER_API_KEY:
    st.warning(
        "No OPENROUTER_API_KEY found. Add it to a local `.env` file "
        "(see `.env.example`), or set it in Streamlit Cloud → Manage app → Secrets."
    )

# ---------------------------------------------------------------------------
# Sidebar -- card-styled sections instead of plain default widgets
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<p class="zenda-sidebar-title">👑 Zenda Scholar</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="zenda-sidebar-subtitle">Study Assistant for The Prisoner of Zenda</p>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="zenda-sidebar-card">', unsafe_allow_html=True)
    st.markdown("#### ⚙️ Settings")
    retrieval_k = st.slider("Chunks to retrieve before filtering", 4, 15, 8)
    max_context_chunks = st.slider("Max sources in final context", 1, 5, 3)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="zenda-sidebar-card">', unsafe_allow_html=True)
    st.markdown("#### 🔍 How retrieval works")
    st.markdown(
        "`hybrid = 0.4 × BM25 + 0.6 × all-MiniLM-L6-v2 embeddings`\n\n"
        "BM25 catches exact character names and places; embeddings catch "
        "questions phrased differently from the book's own wording."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.caption("Built for *The Prisoner of Zenda* — 22 chapters, Anthony Hope (1894).")

# ---------------------------------------------------------------------------
# Question input, with a few example "chips" to get students started
# ---------------------------------------------------------------------------
if "query_input" not in st.session_state:
    st.session_state.query_input = ""

EXAMPLE_QUESTIONS = [
    "Who takes the King's place at the coronation ceremony?",
    "How does Duke Michael die at the end of the novel?",
    "Who is Antoinette de Mauban?",
]

st.markdown("**Try an example:**")
chip_cols = st.columns(len(EXAMPLE_QUESTIONS))
for col, example in zip(chip_cols, EXAMPLE_QUESTIONS):
    with col:
        st.markdown('<div class="zenda-chip">', unsafe_allow_html=True)
        if st.button(example, key=f"chip_{example}"):
            st.session_state.query_input = example
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

query = st.text_input(
    "Your question",
    placeholder="e.g. Why must Rudolf give up Princess Flavia even though she loves him?",
    key="query_input",
)

ask_clicked = st.button("Ask Zenda Scholar", type="primary")

# ---------------------------------------------------------------------------
# Answer + sources
# ---------------------------------------------------------------------------
if ask_clicked and query.strip():
    with st.spinner("Retrieving relevant chapters..."):
        try:
            context_package = retrieve_module.build_context_package(
                query,
                retrieval_k=retrieval_k,
                max_context_chunks=max_context_chunks,
            )
        except Exception as e:
            st.error(
                "Could not retrieve context. Make sure you have run "
                "`python 05_create_chroma_store.py` at least once to build the "
                f"vector store.\n\nError: {e}"
            )
            st.stop()

    if context_package["num_sources"] == 0:
        st.warning("No relevant chapters were found for this question.")
        st.stop()

    with st.spinner("Consulting the chronicles of Ruritania..."):
        try:
            answer = rag.generate_answer(query, context_package["context_text"])
        except Exception as e:
            st.error(f"Could not generate an answer: {e}")
            st.stop()

    st.markdown(
        f"""
        <div class="zenda-answer-card">
            <h4>📖 Answer</h4>
            <p>{answer}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Sources used")
    for i, row in enumerate(context_package["selected"], start=1):
        currency_label = "✅ CURRENT" if row["is_current"] else "⚠️ OUTDATED / SUPERSEDED"
        with st.expander(f"Source {i}: {row['title']} — {row['chapter_title']} ({currency_label})"):
            st.write(row["chunk_text"])

elif ask_clicked:
    st.warning("Please type a question first.")

st.markdown(
    '<div class="zenda-footer">Zenda Scholar &middot; RAG study assistant for '
    "<em>The Prisoner of Zenda</em> &middot; hybrid retrieval + gpt-4o-mini</div>",
    unsafe_allow_html=True,
)
