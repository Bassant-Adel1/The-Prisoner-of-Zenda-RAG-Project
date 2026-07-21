"""
streamlit_app.py

The user-facing app: a study assistant for "The Prisoner of Zenda" that answers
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

st.set_page_config(page_title="Prisoner of Zenda — Study Assistant", page_icon="📖")

st.title("📖 The Prisoner of Zenda — Study Assistant")
st.caption(
    "Ask a plot or character question in your own words. The answer is grounded "
    "in the novel's own chapters, with sources cited."
)

if not rag.OPENROUTER_API_KEY:
    st.warning(
        "No OPENROUTER_API_KEY found. Add it to a local `.env` file "
        "(see `.env.example`), or set it in Streamlit Cloud → Manage app → Secrets."
    )

with st.sidebar:
    st.header("Settings")
    retrieval_k = st.slider("Chunks to retrieve before filtering", 4, 15, 8)
    max_context_chunks = st.slider("Max sources in final context", 1, 5, 3)
    st.markdown("---")
    st.markdown(
        "**Hybrid retrieval:**\n\n"
        "`hybrid = 0.4 × BM25 + 0.6 × all-MiniLM-L6-v2 embeddings`"
    )

query = st.text_input(
    "Your question",
    placeholder="e.g. Who takes the King's place at the coronation ceremony?",
)

ask_clicked = st.button("Ask", type="primary")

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

    with st.spinner("Generating answer..."):
        try:
            answer = rag.generate_answer(query, context_package["context_text"])
        except Exception as e:
            st.error(f"Could not generate an answer: {e}")
            st.stop()

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources used")
    for i, row in enumerate(context_package["selected"], start=1):
        currency_label = "✅ CURRENT" if row["is_current"] else "⚠️ OUTDATED / SUPERSEDED"
        with st.expander(f"Source {i}: {row['title']} — {row['chapter_title']} ({currency_label})"):
            st.write(row["chunk_text"])

elif ask_clicked:
    st.warning("Please type a question first.")
