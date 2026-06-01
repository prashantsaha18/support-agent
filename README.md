# 🤖 Intelligent Support Agent

A context-aware RAG chatbot: **Streamlit** UI · **ChromaDB** vector search · **Gemini 1.5 Flash** generation.  
Answers questions from your own knowledge base — grounded, sourced, no hallucinations.

---

## Features

| Feature | Details |
|---|---|
| RAG pipeline | Embed → vector search → rank → stream |
| Streaming answers | Token-by-token via Gemini streaming API |
| Confidence scores | Per-source similarity % shown under each reply |
| Upload documents | Add `.txt` / `.pdf` files live from the UI |
| KB Inspector | Browse all chunks, test retrieval quality |
| Adjustable k | Sidebar slider controls chunks retrieved |

---

## Quick start (local)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set API key (or enter it in the UI sidebar)
export GEMINI_API_KEY="AIza…"

# 3. Run
streamlit run app.py
```

Open **http://localhost:8501** — three pages in the left nav:
- **💬 Support Agent** — main chat
- **📄 Upload Docs** — add your own files
- **🔍 KB Inspector** — browse & test retrieval

---

## Deploy to Streamlit Cloud (free, ~2 min)

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "initial commit"
git remote add origin https://github.com/YOUR_USER/YOUR_REPO.git
git push -u origin main
```

### Step 2 — Create app on Streamlit Cloud
1. Go to **https://share.streamlit.io** → **New app**
2. Repository: `YOUR_USER/YOUR_REPO`, Branch: `main`, Main file: `app.py`
3. Click **Advanced settings → Secrets**, paste:
   ```toml
   GEMINI_API_KEY = "AIza-your-key-here"
   ```
4. Click **Deploy** ✅

---

## Extend the knowledge base

**Option A — Edit `BUILTIN_DOCS` in `app.py`:**
```python
{"id": "my-doc-1", "source": "My Manual · §1", "text": "..."},
```

**Option B — Upload via UI:**  
Go to the **📄 Upload Docs** page and drag in any `.txt` or `.pdf`.

**Option C — Load from a folder at startup:**
```python
from pathlib import Path
for p in Path("docs/").glob("*.txt"):
    chunks = chunk_text(p.read_text(), source=p.name)
    col.add(ids=[c["id"] for c in chunks], ...)
```

---

## Architecture

```
User question
      │
      ▼
[1] Embed query        ←  sentence-transformers/all-MiniLM-L6-v2
      │
      ▼
[2] Vector search      ←  ChromaDB cosine similarity
      │
      ▼
[3] Top-k chunks + scores
      │
      ▼
[4] Stream answer      ←  Gemini 1.5 Flash with grounded context
      │
      ▼
Response + source citations + confidence bars
```

---

## File structure

```
support_agent/
├── app.py                      # Main chat page + shared RAG logic
├── pages/
│   ├── 2_📄_Upload_Docs.py     # Document uploader
│   └── 3_🔍_KB_Inspector.py    # Chunk browser + retrieval tester
├── requirements.txt
├── .streamlit/
│   ├── config.toml             # Theme
│   └── secrets.toml            # Local secrets (gitignored)
├── .gitignore
└── README.md
```
