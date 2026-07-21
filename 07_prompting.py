"""
07_prompting.py

Step 7 of the RAG pipeline: build a grounded prompt from a context package and
send it to an LLM via OpenRouter.

This module is imported as `rag` by streamlit_app.py (see that file), so its
two module-level settings -- OPENROUTER_API_KEY and OPENROUTER_MODEL -- are
what streamlit_app.py overrides with Streamlit secrets when deployed:

    rag = importlib.import_module("07_prompting")
    if not rag.OPENROUTER_API_KEY:
        rag.OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", "")
        rag.OPENROUTER_MODEL = st.secrets.get("OPENROUTER_MODEL", rag.OPENROUTER_MODEL)

Locally, the same two values are read from .env (see .env.example).
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def build_prompt(query, context_text):
    """A single grounded prompt: only use the provided context, cite sources by
    number, flag OUTDATED vs. CURRENT conflicts, and say so plainly if the
    context is not enough to answer."""
    return f"""You are a study assistant answering questions about Anthony Hope's
novel "The Prisoner of Zenda" for a Thanaweya Amma English literature student.

Answer using only the context below.

Rules:
1. Do not use outside knowledge or plot details you were not given here.
2. If the context is not enough to answer, say so clearly instead of guessing.
3. If sources disagree (a source marked OUTDATED / SUPERSEDED vs. one marked
   CURRENT), prefer the CURRENT source and briefly mention the conflict.
4. Cite the source numbers you used, e.g. "(Source 1)".
5. Keep the answer clear and exam-appropriate: 3-6 sentences.

Question:
{query}

Context:
{context_text}
"""


def call_llm(prompt, temperature=0.0, max_tokens=500):
    """Send a prompt to the configured OpenRouter model and return the answer text.
    Reads OPENROUTER_API_KEY / OPENROUTER_MODEL fresh from this module's globals
    on every call, so Streamlit can set them after import (see module docstring)."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to your .env file locally, "
            "or configure it in Streamlit Cloud secrets when deployed."
        )

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


def generate_answer(query, context_text):
    """Convenience wrapper: build the prompt and call the LLM in one step."""
    prompt = build_prompt(query, context_text)
    return call_llm(prompt)


if __name__ == "__main__":
    sample_context = (
        "[Source 1] Chapter 5 | CURRENT\n"
        "Rudolf the Fifth was crowned King, Rudolf Rassendyll standing in his place."
    )
    sample_prompt = build_prompt("Who takes the King's place at the coronation ceremony?", sample_context)
    print("=== Prompt ===")
    print(sample_prompt)
    print()
    if OPENROUTER_API_KEY:
        print("=== Answer ===")
        print(call_llm(sample_prompt))
    else:
        print("(Skipping live call: OPENROUTER_API_KEY not set in .env)")
