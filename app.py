"""
Step 3: Streamlit UI.
Run:  streamlit run app.py
"""
import time

import streamlit as st

import rag  # loads the embedding model + database once (Python caches the import)

st.set_page_config(page_title="Farmer Scheme Assistant", page_icon="🌾")
st.title("🌾 Farmer Scheme Assistant")
st.caption("Ask in Tamil or English. Answers come only from official scheme documents.")

EXAMPLES = [
    "Who is eligible for PM-KISAN?",
    "PM-KISAN திட்டத்தில் யார் தகுதியானவர்?",
    "How is crop insurance premium calculated under PMFBY?",
    "What is the price of rice in Coimbatore today?",  # should be refused
]

if "question" not in st.session_state:
    st.session_state.question = ""

st.write("**Try an example:**")
cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
        st.session_state.question = ex

top_k = st.sidebar.slider("Chunks to retrieve (top-k)", 2, 12, rag.TOP_K)
st.sidebar.caption("More chunks = more context for Gemini, but a longer prompt. Try 4, 8, 10.")

question = st.text_input("Your question", key="question")

if st.button("Ask", type="primary") and question.strip():
    start = time.time()
    with st.spinner("Searching documents and generating answer..."):
        try:
            result = rag.answer(question.strip(), k=top_k)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()
    elapsed = time.time() - start

    if result["refused"]:
        st.warning(result["answer"])
    else:
        st.success("Answer")
        st.write(result["answer"])

    st.caption(f"Response time: {elapsed:.1f} s")
    tm = result.get("timings")
    if tm:
        st.caption(
            f"⏱ translate {tm['translate_s']}s · search {tm['search_s']}s · Gemini {tm['gemini_s']}s"
        )
    mi = result.get("model_info")
    if mi:
        st.caption(f"🤖 Answered by {mi['model']}")
        for name, secs, err in mi["failed"]:
            st.caption(f"⚠️ {name} failed after {secs}s: {err}")
    if result.get("search_query") and result["search_query"] != question.strip():
        st.caption(f"🔎 Searched documents as: {result['search_query']}")

    if result["sources"]:
        st.subheader("Sources")
        for source, page in result["sources"]:
            st.write(f"📄 {source}, page {page}")

    with st.expander("Retrieved chunks and similarity scores (for debugging)", expanded=True):
        for h in result["hits"]:
            st.markdown(f"**{h['source']}, page {h['page']}**: similarity `{h['similarity']}`")
            st.text(h["text"])