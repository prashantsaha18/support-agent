import streamlit as st
import google.generativeai as genai
import chromadb
from chromadb.utils import embedding_functions
import os, time, hashlib

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Support Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
* { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }

/* ── Layout ── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f1117 0%, #1a1d2e 100%);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b27 100%);
    border-right: 1px solid rgba(29,158,117,0.2);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stMarkdown h2 { color: #fff !important; }

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #1D9E75 0%, #0f6e51 50%, #0a4d38 100%);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px rgba(29,158,117,0.3);
    position: relative;
    overflow: hidden;
}
.app-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.app-header h1 {
    color: #fff !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    margin: 0 !important;
    letter-spacing: -0.5px;
}
.app-header p {
    color: rgba(255,255,255,0.75) !important;
    font-size: 14px !important;
    margin: 6px 0 0 !important;
}
.header-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 12px; color: #fff;
    font-weight: 500; margin-top: 12px; margin-right: 6px;
    backdrop-filter: blur(4px);
}

/* ── Chat area ── */
.chat-container {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
    min-height: 100px;
}
.msg-wrap { overflow: hidden; margin-bottom: 16px; }

.user-row {
    display: flex; justify-content: flex-end; align-items: flex-end; gap: 10px;
}
.bot-row {
    display: flex; justify-content: flex-start; align-items: flex-start; gap: 10px;
}
.avatar {
    width: 34px; height: 34px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; flex-shrink: 0;
}
.user-avatar { background: linear-gradient(135deg, #1D9E75, #0f6e51); }
.bot-avatar  { background: linear-gradient(135deg, #2d3748, #4a5568); border: 1px solid rgba(255,255,255,0.1); }

.user-msg {
    background: linear-gradient(135deg, #1D9E75, #15805e);
    color: #fff;
    border-radius: 18px 18px 4px 18px;
    padding: 12px 18px;
    max-width: 72%;
    font-size: 14px; line-height: 1.6;
    box-shadow: 0 4px 16px rgba(29,158,117,0.3);
}
.bot-msg {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.1);
    color: #e2e8f0;
    border-radius: 18px 18px 18px 4px;
    padding: 12px 18px;
    max-width: 72%;
    font-size: 14px; line-height: 1.6;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 16px rgba(0,0,0,0.2);
}
.bot-msg-error {
    background: rgba(220, 53, 69, 0.1);
    border: 1px solid rgba(220, 53, 69, 0.3);
    color: #ff8080;
    border-radius: 18px 18px 18px 4px;
    padding: 12px 18px;
    max-width: 72%;
    font-size: 14px; line-height: 1.6;
}
.msg-time {
    font-size: 11px; color: rgba(255,255,255,0.3);
    margin-top: 4px; text-align: right;
}

/* ── Source tags ── */
.sources-row { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }
.source-tag {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 11px; color: #1D9E75;
    background: rgba(29,158,117,0.12);
    border: 1px solid rgba(29,158,117,0.3);
    border-radius: 20px;
    padding: 3px 10px;
    font-weight: 500;
}
.conf-pill {
    background: rgba(29,158,117,0.25);
    border-radius: 10px;
    padding: 1px 6px;
    font-size: 10px;
    font-weight: 600;
    color: #4ade80;
}

/* ── Suggestion chips ── */
.chip-grid { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 20px; }

/* ── Pipeline ── */
.pipeline-step {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 12px; border-radius: 8px; margin: 3px 0;
    font-size: 12px; font-weight: 500; transition: all 0.3s;
}
.pipeline-active {
    background: rgba(29,158,117,0.2);
    border: 1px solid rgba(29,158,117,0.4);
    color: #4ade80 !important;
}
.pipeline-active .step-icon { animation: pulse 1s infinite; }
.pipeline-done {
    background: rgba(255,255,255,0.03);
    color: rgba(255,255,255,0.3) !important;
    text-decoration: line-through;
}
.pipeline-idle { color: rgba(255,255,255,0.35) !important; }
.step-num {
    width: 20px; height: 20px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 700; flex-shrink: 0;
}
.step-num-active { background: #1D9E75; color: #fff; }
.step-num-done   { background: rgba(255,255,255,0.1); color: rgba(255,255,255,0.3); }
.step-num-idle   { background: rgba(255,255,255,0.05); color: rgba(255,255,255,0.2); }

@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.5} }

/* ── Sidebar metrics ── */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
}
div[data-testid="metric-container"] label { color: rgba(255,255,255,0.5) !important; }
div[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #fff !important; }

/* ── Input bar ── */
[data-testid="stChatInput"] textarea {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-size: 14px !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(29,158,117,0.6) !important;
    box-shadow: 0 0 0 3px rgba(29,158,117,0.15) !important;
}

/* ── Buttons ── */
.stButton button {
    background: rgba(29,158,117,0.15) !important;
    border: 1px solid rgba(29,158,117,0.35) !important;
    color: #4ade80 !important;
    border-radius: 8px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    transition: all 0.2s !important;
}
.stButton button:hover {
    background: rgba(29,158,117,0.3) !important;
    border-color: rgba(29,158,117,0.6) !important;
    transform: translateY(-1px);
}

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* ── No-key banner ── */
.no-key-banner {
    background: rgba(255, 193, 7, 0.1);
    border: 1px solid rgba(255, 193, 7, 0.3);
    border-radius: 12px;
    padding: 14px 18px;
    color: #ffd60a;
    font-size: 13px;
    margin-bottom: 16px;
}
.key-ok-banner {
    background: rgba(29,158,117,0.1);
    border: 1px solid rgba(29,158,117,0.3);
    border-radius: 12px;
    padding: 10px 16px;
    color: #4ade80;
    font-size: 12px;
    font-weight: 500;
    margin-bottom: 8px;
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
    words = text.split()
    chunks, i, idx = [], 0, 0
    while i < len(words):
        chunk_words = words[i: i + chunk_size]
        chunk_id = hashlib.md5(f"{source}-{idx}".encode()).hexdigest()[:12]
        chunks.append({"id": chunk_id, "source": f"{source} (chunk {idx+1})", "text": " ".join(chunk_words)})
        i += chunk_size - overlap
        idx += 1
    return chunks

# ── Vector DB ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 Initialising knowledge base…")
def get_collection():
    client = chromadb.EphemeralClient()
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    col = client.get_or_create_collection(
        name="support_kb", embedding_function=ef, metadata={"hnsw:space": "cosine"}
    )
    if col.count() == 0:
        col.add(
            ids=[d["id"] for d in BUILTIN_DOCS],
            documents=[d["text"] for d in BUILTIN_DOCS],
            metadatas=[{"source": d["source"]} for d in BUILTIN_DOCS],
        )
    return col

# ── API key resolution (no UI input — secrets / env only) ────────────────────
def _resolve_api_key() -> str:
    """Priority: st.secrets → environment variable."""
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")

# ── Gemini client ─────────────────────────────────────────────────────────────
def get_client():
    key = _resolve_api_key()
    if not key:
        return None
    genai.configure(api_key=key)
    try:
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=(
                "You are a precise support agent. Answer using ONLY the provided context. "
                "If the answer isn't in the context, say so clearly. Be concise and helpful."
            ),
        )
        return model
    except Exception:
        # Fallback: system_instruction not supported in older SDK
        return genai.GenerativeModel(model_name="gemini-1.5-flash")

# ── RAG pipeline ──────────────────────────────────────────────────────────────
def rag_query(question: str, k: int = 4) -> dict:
    col = get_collection()
    results = col.query(query_texts=[question], n_results=k)
    chunks  = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    scores  = [round((1 - d) * 100) for d in results["distances"][0]]

    context = "\n\n".join(f"[Source: {src}]\n{chunk}" for src, chunk in zip(sources, chunks))

    model = get_client()
    if not model:
        return {
            "answer": "⚠️ No Gemini API key configured. Please set GEMINI_API_KEY in Streamlit secrets.",
            "sources": [], "scores": [], "chunks_used": 0, "error": True,
        }

    user_prompt = (
        "Answer ONLY using the context below. "
        "If the answer is not in the context, say 'I don't have information on that in the knowledge base.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )

    try:
        full_text = ""
        stream_ph = st.empty()
        for chunk_resp in model.generate_content(user_prompt, stream=True):
            try:
                if chunk_resp.text:
                    full_text += chunk_resp.text
                    stream_ph.markdown(
                        f'<div class="chat-container" style="margin-bottom:0">'
                        f'<div class="bot-row"><div class="avatar bot-avatar">🤖</div>'
                        f'<div class="bot-msg">{full_text}▌</div></div></div>',
                        unsafe_allow_html=True,
                    )
            except Exception:
                continue
        stream_ph.empty()

        if not full_text:
            full_text = "I wasn't able to generate a response. Please try again."

        return {"answer": full_text, "sources": sources, "scores": scores,
                "chunks_used": len(chunks), "error": False}

    except Exception as e:
        return {
            "answer": f"❌ API error: {str(e)}",
            "sources": [], "scores": [], "chunks_used": 0, "error": True,
        }

# ── Session state ─────────────────────────────────────────────────────────────
defaults = {
    "messages": [], "total_chunks": 0, "pipeline_stage": -1,
    "uploaded_doc_names": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Support Agent")
    st.caption("RAG · ChromaDB · Gemini 1.5 Flash")

    # API key status (no input — just status indicator)
    api_key = _resolve_api_key()
    if api_key:
        st.markdown(
            '<div class="key-ok-banner">🔐 API key configured ✓</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="no-key-banner">⚠️ <b>No API key found</b><br>'
            'Set <code>GEMINI_API_KEY</code> in Streamlit secrets.</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Pipeline visualiser
    st.markdown("**⚙️ RAG Pipeline**")
    stage = st.session_state.pipeline_stage
    steps = [("🔤", "Embed query"), ("🔍", "Vector search"), ("📊", "Rank chunks"), ("✨", "Generate")]
    for i, (icon, label) in enumerate(steps):
        if stage == i:
            cls, ncls = "pipeline-active", "step-num-active"
        elif stage > i:
            cls, ncls = "pipeline-done", "step-num-done"
        else:
            cls, ncls = "pipeline-idle", "step-num-idle"
        st.markdown(
            f'<div class="pipeline-step {cls}">'
            f'<span class="step-num {ncls}">{i+1}</span>'
            f'<span class="step-icon">{icon}</span> {label}</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Knowledge base
    st.markdown("**📚 Knowledge Base**")
    for name in ["API Reference", "User Guide", "Release Notes", "Pricing FAQ"]:
        st.caption(f"🟢 {name}")
    for name in st.session_state.uploaded_doc_names:
        st.caption(f"🔵 {name} *(uploaded)*")

    st.divider()

    # Session stats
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

# ── Main header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>💬 Intelligent Support Agent</h1>
    <p>Grounded answers from your knowledge base — no hallucinations, every answer cited.</p>
    <div>
        <span class="header-badge">⚡ RAG Architecture</span>
        <span class="header-badge">🧠 Gemini 1.5 Flash</span>
        <span class="header-badge">🗄️ ChromaDB</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Knowledge base init
try:
    get_collection()
    kb_ready = True
except Exception as e:
    st.error(f"Knowledge base failed to load: {e}")
    kb_ready = False

# ── Suggestion chips ──────────────────────────────────────────────────────────
if not st.session_state.messages and kb_ready:
    st.markdown("**✨ Try asking:**")
    chips = [
        "How does API authentication work?",
        "What is RAG and why does it reduce hallucinations?",
        "How are embeddings used for vector search?",
        "What's included in the Enterprise plan?",
        "How do webhook retries work?",
    ]
    cols = st.columns(len(chips))
    for col, chip in zip(cols, chips):
        if col.button(chip, use_container_width=True, key=f"chip_{chip[:12]}"):
            st.session_state._pending = chip
            st.rerun()

st.divider()

# ── Render chat history ───────────────────────────────────────────────────────
if st.session_state.messages:
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="msg-wrap"><div class="user-row">'
                f'<div class="user-msg">{msg["content"]}</div>'
                f'<div class="avatar user-avatar">👤</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        else:
            src_html = ""
            if msg.get("sources"):
                src_html = '<div class="sources-row">'
                for src, score in zip(msg["sources"][:3], msg["scores"][:3]):
                    short = src.split("·")[-1].strip() if "·" in src else src
                    src_html += (
                        f'<span class="source-tag">📄 {short}'
                        f' <span class="conf-pill">{score}%</span></span>'
                    )
                src_html += '</div>'

            bubble_cls = "bot-msg-error" if msg.get("error") else "bot-msg"
            st.markdown(
                f'<div class="msg-wrap"><div class="bot-row">'
                f'<div class="avatar bot-avatar">🤖</div>'
                f'<div>'
                f'<div class="{bubble_cls}">{msg["content"]}</div>'
                f'{src_html}'
                f'</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown('</div>', unsafe_allow_html=True)

# ── Chat input ────────────────────────────────────────────────────────────────
question = st.chat_input("Ask anything in the knowledge base…")
if hasattr(st.session_state, "_pending"):
    question = st.session_state._pending
    del st.session_state._pending

if question and kb_ready:
    st.session_state.messages.append({"role": "user", "content": question})

    # Animate pipeline stages without re-running mid-loop
    for s in range(4):
        st.session_state.pipeline_stage = s
        time.sleep(0.2)

    result = rag_query(question, k=top_k)
    st.session_state.total_chunks += result.get("chunks_used", 0)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result.get("sources", []),
        "scores":  result.get("scores", []),
        "chunks_used": result.get("chunks_used", 0),
        "error": result.get("error", False),
    })
    st.session_state.pipeline_stage = -1
    st.rerun()