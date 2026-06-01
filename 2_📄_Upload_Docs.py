"""
Upload Docs page — add .txt or .pdf files to the live knowledge base.
"""
import streamlit as st
import os, hashlib, io
from app import get_collection, chunk_text   # shared cache

st.set_page_config(page_title="Upload Docs", page_icon="📄", layout="wide")

st.markdown("## 📄 Upload Documents")
st.caption("Add your own files to the knowledge base. Chunks are embedded and searchable immediately.")

# ── session defaults ──────────────────────────────────────────────────────────
if "uploaded_doc_names" not in st.session_state:
    st.session_state.uploaded_doc_names = []

col_up, col_kb = st.columns([1, 1], gap="large")

# ── Upload panel ──────────────────────────────────────────────────────────────
with col_up:
    st.markdown("### Add files")
    uploaded = st.file_uploader(
        "Drag & drop .txt or .pdf files",
        type=["txt", "pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    chunk_size = st.slider("Chunk size (words)", 100, 800, 400, step=50,
                           help="Smaller = more precise retrieval. Larger = more context per chunk.")
    overlap    = st.slider("Overlap (words)",    20,  200,  60, step=10,
                           help="Words shared between consecutive chunks to avoid boundary gaps.")

    if uploaded:
        if st.button("➕ Add to knowledge base", type="primary", use_container_width=True):
            col = get_collection()
            added, skipped = 0, 0

            for f in uploaded:
                name = f.name
                raw_bytes = f.read()

                # Extract text
                if name.endswith(".pdf"):
                    try:
                        import pypdf
                        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
                        text = "\n".join(p.extract_text() or "" for p in reader.pages)
                    except Exception as e:
                        st.warning(f"Could not read {name}: {e}")
                        continue
                else:
                    text = raw_bytes.decode("utf-8", errors="replace")

                if not text.strip():
                    st.warning(f"{name} appears empty — skipped.")
                    continue

                chunks = chunk_text(text, source=name,
                                    chunk_size=chunk_size, overlap=overlap)

                # Upsert (skip existing ids)
                existing_ids = set(col.get(include=[])["ids"])
                new_chunks = [c for c in chunks if c["id"] not in existing_ids]

                if new_chunks:
                    col.add(
                        ids=[c["id"] for c in new_chunks],
                        documents=[c["text"] for c in new_chunks],
                        metadatas=[{"source": c["source"]} for c in new_chunks],
                    )
                    added += len(new_chunks)
                    if name not in st.session_state.uploaded_doc_names:
                        st.session_state.uploaded_doc_names.append(name)
                else:
                    skipped += 1

            if added:
                st.success(f"✅ Added {added} chunk(s) from {len(uploaded)} file(s).")
            if skipped:
                st.info(f"ℹ️ {skipped} file(s) already indexed — skipped.")
            st.rerun()

# ── Current KB contents ───────────────────────────────────────────────────────
with col_kb:
    st.markdown("### Current knowledge base")
    col = get_collection()
    total = col.count()
    st.metric("Total chunks indexed", total)

    if total > 0:
        # Show a sample of sources
        data = col.get(include=["metadatas"], limit=200)
        seen_sources = {}
        for meta in data["metadatas"]:
            src_base = meta["source"].split(" (chunk")[0]
            seen_sources[src_base] = seen_sources.get(src_base, 0) + 1

        st.markdown("**Indexed sources:**")
        for src, count in sorted(seen_sources.items()):
            tag = "🔵" if src in st.session_state.uploaded_doc_names else "🟢"
            st.caption(f"{tag} {src} — {count} chunk(s)")

        st.divider()
        if st.button("🗑️ Remove uploaded docs", use_container_width=True):
            if st.session_state.uploaded_doc_names:
                # Get IDs of uploaded chunks
                all_data = col.get(include=["metadatas"])
                ids_to_delete = [
                    id_ for id_, meta in zip(all_data["ids"], all_data["metadatas"])
                    if any(
                        name in meta["source"]
                        for name in st.session_state.uploaded_doc_names
                    )
                ]
                if ids_to_delete:
                    col.delete(ids=ids_to_delete)
                st.session_state.uploaded_doc_names = []
                st.success(f"Removed {len(ids_to_delete)} uploaded chunk(s).")
                st.rerun()
            else:
                st.info("No uploaded docs to remove.")
    else:
        st.info("Knowledge base is empty.")

st.divider()
st.markdown("""
**Tips:**
- Upload product docs, FAQs, manuals, or any plain text files.
- The agent will cite the filename and chunk number in every answer.
- PDF extraction requires `pypdf` (`pip install pypdf`).
- Uploads persist for the session only — re-upload after a restart.
""")
