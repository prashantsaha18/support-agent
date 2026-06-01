"""
KB Inspector — browse chunks, run test queries, see similarity scores.
"""
import streamlit as st
from app import get_collection

st.set_page_config(page_title="KB Inspector", page_icon="🔍", layout="wide")

st.markdown("## 🔍 Knowledge Base Inspector")
st.caption("Browse indexed chunks and test retrieval quality before going live.")

col = get_collection()
total = col.count()

if total == 0:
    st.warning("Knowledge base is empty. Add documents on the Upload Docs page.")
    st.stop()

# ── Stats row ─────────────────────────────────────────────────────────────────
m1, m2, m3 = st.columns(3)
m1.metric("Total chunks", total)

all_data = col.get(include=["metadatas"])
sources = set(m["source"].split(" (chunk")[0] for m in all_data["metadatas"])
m2.metric("Unique documents", len(sources))

avg_len = sum(len(d.split()) for d in col.get(include=["documents"])["documents"]) // max(total, 1)
m3.metric("Avg chunk length", f"{avg_len} words")

st.divider()

# ── Test retrieval ────────────────────────────────────────────────────────────
st.markdown("### Test retrieval")
test_query = st.text_input("Enter a test query:", placeholder="e.g. how do I refresh my token?")
k_test = st.slider("k (chunks to retrieve)", 1, 10, 4, key="k_test")

if test_query:
    results = col.query(query_texts=[test_query], n_results=k_test)
    chunks   = results["documents"][0]
    metas    = results["metadatas"][0]
    dists    = results["distances"][0]

    st.markdown(f"**Top {len(chunks)} results for:** *{test_query}*")
    for i, (chunk, meta, dist) in enumerate(zip(chunks, metas, dists)):
        score = round((1 - dist) * 100)
        color = "#1D9E75" if score >= 70 else "#e6a817" if score >= 45 else "#cc4b4b"
        with st.expander(f"#{i+1} — {meta['source']}  |  similarity: {score}%", expanded=i == 0):
            st.markdown(
                f'<div style="border-left: 3px solid {color}; padding-left: 12px; '
                f'font-size: 13px; line-height: 1.6; color: #333">{chunk}</div>',
                unsafe_allow_html=True,
            )
            st.progress(score / 100)

st.divider()

# ── Browse all chunks ─────────────────────────────────────────────────────────
st.markdown("### Browse all chunks")
source_list = sorted(sources)
selected_source = st.selectbox("Filter by source", ["All"] + source_list)

browse_data = col.get(include=["documents", "metadatas"])
rows = list(zip(browse_data["ids"], browse_data["documents"], browse_data["metadatas"]))

if selected_source != "All":
    rows = [r for r in rows if selected_source in r[2]["source"]]

st.caption(f"Showing {len(rows)} chunk(s)")
for id_, doc, meta in rows[:50]:   # cap at 50 for performance
    with st.expander(meta["source"], expanded=False):
        st.text(doc)
        st.caption(f"ID: `{id_}`")

if len(rows) > 50:
    st.info(f"Showing first 50 of {len(rows)} chunks. Filter by source to see more.")
