import streamlit as st
import google.generativeai as genai
import chromadb
from chromadb.utils import embedding_functions
import os, time, hashlib, re

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Support Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
#MainMenu, footer, header { visibility: hidden; }

.user-msg {
  background: #1D9E75; color: #E1F5EE;
  border-radius: 18px 18px 4px 18px;
  padding: 10px 16px; margin: 4px 0;
  display: inline-block; max-width: 80%;
  float: right; clear: both;
  font-size: 14px; line-height: 1.55;
}
.bot-msg {
  background: #f0f2f6; color: #111;
  border-radius: 18px 18px 18px 4px;
  padding: 10px 16px; margin: 4px 0;
  display: inline-block; max-width: 80%;
  float: left; clear: both;
  font-size: 14px; line-height: 1.55;
}
.source-tag {
  font-size: 11px; color: #1D9E75;
  background: #E1F5EE; border-radius: 4px;
  padding: 2px 8px; margin: 3px 2px 0 0;
  display: inline-block;
}
.conf-bar-wrap {
  height: 4px; width: 80px; background: #e0e0e0;
  border-radius: 2px; display: inline-block;
  vertical-align: middle; margin-left: 6px;
}
.conf-bar {
  height: 4px; border-radius: 2px; background: #1D9E75;
}
.msg-wrap { overflow: hidden; margin-bottom: 10px; }
.pipe-active {
  background: #E1F5EE; border-left: 3px solid #1D9E75;
  padding: 6px 10px; border-radius: 4px;
  font-size: 12px; color: #0F6E56; margin: 3px 0;
}
.pipe-done {
  padding: 6px 10px; border-radius: 4px;
  font-size: 12px; color: #aaa; margin: 3px 0;
  text-decoration: line-through;
}
.pipe-idle {
  padding: 6px 10px; border-radius: 4px;
  font-size: 12px; color: #bbb; margin: 3px 0;
}
div[data-testid="metric-container"] {
  background: #f8f9fa;
  border: 0.5px solid #e0e0e0;
  border-radius: 8px; padding: 8px 12px;
}
</style>
""", unsafe_allow_html=True)

# ── Built-in knowledge base ───────────────────────────────────────────────────
BUILTIN_DOCS = [
    {"id": "auth-1",    "source": "API Reference · §2.1 Auth",
     "text": "Authentication uses Bearer tokens passed in the Authorization header. Tokens are generated from the developer dashboard under Settings > API Keys. Each token is tied to a single user and can be scoped to specific endpoints for security."},
    {"id": "auth-2",    "source": "API Reference · §2.2 Token Lifecycle",
     "text": "Access tokens expire after 24 hours. Use the /auth/refresh endpoint with your refresh token to obtain a new access token without requiring the user to log in again. Refresh tokens are valid for 30 days."},
    {"id": "embed-1",   "source": "API Reference · §4.3 Embeddings",
     "text": "The /embed endpoint converts text into a 768-dimensional vector using a fine-tuned sentence transformer. Submit a JSON body with a 'text' field. Batch requests accept up to 100 strings per call. Embeddings are normalized by default."},
    {"id": "embed-2",   "source": "User Guide · §7 Vector Search",
     "text": "Vector search works by computing cosine similarity between the query embedding and all stored document embeddings. The top-k most similar chunks are returned. We recommend k=5 for conversational agents and k=10 for research tasks."},
    {"id": "rag-1",     "source": "User Guide · §7 Architecture",
     "text": "Retrieval-Augmented Generation (RAG) grounds the language model in retrieved document chunks before generating a response. The model receives the retrieved context in its prompt and is instructed to only use that context, dramatically reducing hallucinations."},
    {"id": "rag-2",     "source": "User Guide · §7.2 Chunking Strategy",
     "text": "Documents are split into overlapping chunks of 512 tokens with a 64-token overlap. This ensures context is preserved at boundaries. Metadata such as document title, section, and page number is stored alongside each chunk in the vector database."},
    {"id": "pricing-1", "source": "Pricing FAQ · §1 Overview",
     "text": "All API calls are metered per 1,000 tokens. Embedding calls cost $0.0001 per 1K tokens. Chat completions cost $0.002 per 1K tokens for standard models. There are no monthly minimums on the Developer plan."},
    {"id": "pricing-2", "source": "Pricing FAQ · §3 Enterprise",
     "text": "Enterprise plans include dedicated rate limits, SLA guarantees of 99.9% uptime, and a 30% discount on all API calls. Batch endpoints offer an additional 20% reduction. Custom contracts available for usage above $5,000/month."},
    {"id": "webhook-1", "source": "API Reference · §6 Webhooks",
     "text": "REST API webhooks are registered via POST /webhooks with a target URL and event types. Supported events include: message.created, session.ended, and error.occurred. Webhook payloads are signed with HMAC-SHA256 using your webhook secret."},
    {"id": "webhook-2", "source": "API Reference · §6.2 Retries",
     "text": "Failed webhook deliveries are retried up to 5 times with exponential backoff starting at 10 seconds. After all retries are exhausted, an alert is sent to the registered admin email and the event is logged in the dashboard."},
    {"id": "nlp-1",     "source": "User Guide · §3 NLP Models",
     "text": "The platform supports fine-tuning lightweight transformer layers on your domain data. Upload a JSONL file with prompt-completion pairs via the /fine-tune endpoint. Training typically completes in 2-4 hours for datasets under 10,000 examples."},
    {"id": "release-1", "source": "Release Notes · v2.1",
     "text": "Version 2.1 introduced streaming responses, batch embedding endpoints, and the ability to store up to 10 million vectors per collection. The dashboard was redesigned with a new analytics panel showing latency percentiles and token usage over time."},
]

# ── Chunk helper ──────────────────────────────────────────────────────────────
def chunk_text(text: str, source: str, chunk_size: int = 400, overlap: int = 60):
    """Split text into overlapping word-based chunks."""
    words = text.split()
    chunks = []
    i = 0
    idx = 0
    while i < len(words):
        chunk_words = words[i: i + chunk_size]
        chunk_id = hashlib.md5(f"{source}-{idx}".encode()).hexdigest()[:12]
        chunks.append({
            "id": chunk_id,
            "source": f"{source} (chunk {idx + 1})",
            "text": " ".join(chunk_words),
        })
        i += chunk_size - overlap
        idx += 1
    return chunks

# ── Vector DB (shared across pages via cache) ─────────────────────────────────
@st.cache_resource(show_spinner="Initialising knowledge base…")
def get_collection():
    client = chromadb.EphemeralClient()
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    col = client.get_or_create_collection(
        name="support_kb",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    if col.count() == 0:
        col.add(
            ids=[d["id"] for d in BUILTIN_DOCS],
            documents=[d["text"] for d in BUILTIN_DOCS],
            metadatas=[{"source": d["source"]} for d in BUILTIN_DOCS],
        )
    return col

# ── Gemini client (key-aware) ─────────────────────────────────────────────────
def get_client():
    # Priority: session state → st.secrets (Streamlit Cloud) → env var
    key = (
        st.session_state.get("api_key", "")
        or st.secrets.get("GEMINI_API_KEY", "")
        or os.environ.get("GEMINI_API_KEY", "")
    )
    if not key:
        return None
    genai.configure(api_key=key)
    return genai.GenerativeModel(
        model_name="gemini-1.5-flash",
        system_instruction=(
            "You are a precise support agent. Answer using ONLY the provided context. "
            "If the answer isn't in the context, say so. Be concise."
        ),
    )

# ── RAG pipeline ──────────────────────────────────────────────────────────────
def rag_query(question: str, k: int = 4) -> dict:
    col = get_collection()
    results = col.query(query_texts=[question], n_results=k)
    chunks   = results["documents"][0]
    sources  = [m["source"] for m in results["metadatas"][0]]
    # ChromaDB cosine distance → similarity score 0-100
    scores   = [round((1 - d) * 100) for d in results["distances"][0]]

    context = "\n\n".join(
        f"[Source: {src}]\n{chunk}"
        for src, chunk in zip(sources, chunks)
    )

    model = get_client()
    if not model:
        return {
            "answer": "⚠️ No API key set. Enter your Gemini key in the sidebar.",
            "sources": sources[:2], "scores": scores[:2],
            "chunks_used": len(chunks), "streaming": False,
        }

    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    # Streaming response
    full_text = ""
    stream_placeholder = st.empty()
    for chunk_resp in model.generate_content(user_prompt, stream=True):
        if chunk_resp.text:
            full_text += chunk_resp.text
            stream_placeholder.markdown(
                f'<div class="msg-wrap"><div class="bot-msg">🤖 {full_text}▌</div></div>',
                unsafe_allow_html=True,
            )
    stream_placeholder.empty()

    return {
        "answer": full_text,
        "sources": sources, "scores": scores,
        "chunks_used": len(chunks), "streaming": True,
    }

# ── Session state ─────────────────────────────────────────────────────────────
defaults = {
    "messages": [], "total_chunks": 0, "pipeline_stage": -1,
    # Pre-populate from Streamlit Cloud secrets or env var so sidebar shows "Key loaded"
    "api_key": (
        st.secrets.get("GEMINI_API_KEY", "")
        or os.environ.get("GEMINI_API_KEY", "")
    ),
    "uploaded_doc_names": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Support Agent")
    st.caption("RAG · ChromaDB · Gemini 1.5 Flash")
    st.divider()

    with st.expander("🔑 API Key", expanded=not st.session_state.api_key):
        new_key = st.text_input(
            "Google Gemini API Key", value=st.session_state.api_key,
            type="password", placeholder="AIza…",
            help="aistudio.google.com → Get API key",
        )
        if new_key != st.session_state.api_key:
            st.session_state.api_key = new_key
            st.rerun()
        if st.session_state.api_key:
            st.success("Key loaded ✓", icon="✅")
        else:
            st.warning("Demo mode — no key set")

    st.divider()
    st.markdown("**⚙️ RAG Pipeline**")
    stage = st.session_state.pipeline_stage
    for i, (icon, label) in enumerate([
        ("🔤", "Embed query"), ("🔍", "Vector search"),
        ("📊", "Rank chunks"),  ("✨", "Generate"),
    ]):
        if stage == i:
            st.markdown(f'<div class="pipe-active">{icon} {label}</div>', unsafe_allow_html=True)
        elif stage > i:
            st.markdown(f'<div class="pipe-done">{icon} {label}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="pipe-idle">{icon} {label}</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("**📚 Knowledge Base**")
    builtin_names = ["API Reference", "User Guide", "Release Notes", "Pricing FAQ"]
    for name in builtin_names:
        st.caption(f"🟢 {name}")
    for name in st.session_state.uploaded_doc_names:
        st.caption(f"🔵 {name} *(uploaded)*")

    st.divider()
    st.markdown("**📈 Session**")
    c1, c2 = st.columns(2)
    c1.metric("Turns", len(st.session_state.messages) // 2)
    c2.metric("Chunks", st.session_state.total_chunks)

    st.divider()
    top_k = st.slider("Retrieved chunks (k)", 2, 8, 4)
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_chunks = 0
        st.session_state.pipeline_stage = -1
        st.rerun()

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("## 💬 Intelligent Support Agent")
st.caption("Grounded answers from your knowledge base — no hallucinations.")

try:
    get_collection()
    kb_ready = True
except Exception as e:
    st.error(f"Knowledge base failed to load: {e}")
    kb_ready = False

# Suggestion chips
if not st.session_state.messages and kb_ready:
    st.markdown("**Try asking:**")
    chips = [
        "How does API authentication work?",
        "What is RAG and why does it prevent hallucinations?",
        "How are embeddings used for vector search?",
        "What's included in the Enterprise plan?",
        "How do webhook retries work?",
    ]
    cols = st.columns(len(chips))
    for col, chip in zip(cols, chips):
        if col.button(chip, use_container_width=True, key=f"chip_{chip[:10]}"):
            st.session_state._pending = chip
            st.rerun()

st.divider()

# Render history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="msg-wrap"><div class="user-msg">👤 {msg["content"]}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        src_html = ""
        for src, score in zip(msg.get("sources", [])[:3], msg.get("scores", [])[:3]):
            bar_w = max(10, score)
            src_html += (
                f'<span class="source-tag">📄 {src}'
                f'<span class="conf-bar-wrap"><span class="conf-bar" style="width:{bar_w}%"></span></span>'
                f' {score}%</span>'
            )
        st.markdown(
            f'<div class="msg-wrap">'
            f'<div class="bot-msg">🤖 {msg["content"]}</div>'
            f'<div style="clear:both; padding: 4px 2px 0">{src_html}</div>'
            f'<div style="clear:both"></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

# Input
question = st.chat_input("Ask anything in the knowledge base…")
if hasattr(st.session_state, "_pending"):
    question = st.session_state._pending
    del st.session_state._pending

if question and kb_ready:
    st.session_state.messages.append({"role": "user", "content": question})

    # Show user bubble immediately
    st.markdown(
        f'<div class="msg-wrap"><div class="user-msg">👤 {question}</div></div>',
        unsafe_allow_html=True,
    )

    # Animate pipeline stages (update state without re-running mid-loop)
    for s in range(4):
        st.session_state.pipeline_stage = s
        time.sleep(0.2)

    result = rag_query(question, k=top_k)
    st.session_state.total_chunks += result["chunks_used"]

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "scores":  result["scores"],
        "chunks_used": result["chunks_used"],
    })
    st.session_state.pipeline_stage = -1
    st.rerun()