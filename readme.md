# 🥗 Pakistan Food Composition Table – RAG Chatbot

Ask questions about the nutrients in Pakistani foods, traditional dishes and weaning foods.
Answers come **only** from *Food Composition Table for Pakistan (Revised 2001)*.

**Stack:** Python · Flask · FAISS · fastembed (free CPU embeddings) · Groq API (free LLM) · Render (free hosting)

---

## How it works (RAG in 4 steps)

RAG = *Retrieval-Augmented Generation*. The LLM does not "remember" the book; we hand it the right pages for every question.

1. **Chunk** – every food (198), traditional dish (17), weaning mix (9), ranking list ("highest iron…") and key table becomes one short text chunk.
2. **Embed** – on startup each chunk is turned into a vector (a list of numbers that captures meaning) by `BAAI/bge-small-en-v1.5`.
3. **Search** – the vectors go into **FAISS**. Your question is embedded the same way and FAISS returns the closest chunks. Foods whose name appears in your question (e.g. "chapati", "dahi") are always included.
4. **Answer** – the chunks + your question go to **Groq**, which is told to answer only from them.

> The table inside `app.py` was typed in from the scanned PDF (it has no text layer, so reading it live would need OCR, which is too heavy for a free server). Values are exactly as printed, including a few that look like misprints in the book – those are flagged to the model automatically.

---

## Files

| File | Purpose |
|---|---|
| `app.py` | Data, index building, retrieval, Groq call, web UI |
| `requirements.txt` | Python packages |
| `readme.md` | This guide |

---

## 1. Get a free Groq API key

1. Go to https://console.groq.com and sign up.
2. **API Keys → Create API Key**. Copy the key (starts with `gsk_`).

---

## 2. Try it in Google Colab (free)

New notebook → run these cells (upload the three files to the Colab file panel first, or `git clone` your repo):

```python
!pip -q install -r requirements.txt
```
```python
import os
os.environ["GROQ_API_KEY"] = "gsk_your_key_here"   # or use Colab Secrets

import app
app.wait_ready()          # builds the FAISS index (~30-60 s the first time)
print(app.ask("Which vegetable has the most iron?")["answer"])
```
Interactive chat in the notebook:
```python
!python app.py --cli
```

---

## 3. Upload to GitHub (through the website)

1. Sign in at https://github.com → **New repository** → name it e.g. `pk-food-rag` → **Create repository**.
2. Click **uploading an existing file**.
3. Drag in `app.py`, `requirements.txt` and `readme.md` → **Commit changes**.

---

## 4. Deploy on Render (free)

1. Sign in at https://render.com with GitHub.
2. **New + → Web Service** → pick your `pk-food-rag` repo.
3. Fill in:

| Setting | Value |
|---|---|
| Language / Runtime | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT` |
| Instance Type | **Free** |

4. Open **Advanced → Environment Variables** and add:

| Key | Value |
|---|---|
| `GROQ_API_KEY` | your `gsk_…` key |
| `PYTHON_VERSION` | `3.11.9` |

5. (Optional) Advanced → **Health Check Path**: `/health`
6. Click **Create Web Service**. After the build, open the `https://….onrender.com` link.

The page shows *"Building the search index…"* for roughly 30–60 seconds on every cold start, then switches to *Ready*.

---

## Free-tier notes

- Render's free service **sleeps after ~15 min of no traffic**; the first visit afterwards takes about a minute (it re-builds the index).
- Groq's free tier has rate limits; if you hit one the app tells you to wait a minute.
- Optional env vars: `GROQ_MODEL` (default `llama-3.3-70b-versatile`; try `llama-3.1-8b-instant` for higher limits), `TOP_K` (default 10).

## Troubleshooting

| Problem | Fix |
|---|---|
| "GROQ_API_KEY is not set" | Add it under Render → Environment, then redeploy |
| Build fails on `faiss-cpu` | Make sure `PYTHON_VERSION` = `3.11.9` is set |
| Out-of-memory on Render | Keep `--workers 1` as in the start command |
| Odd number in an answer | Check the Sr. No. in the table; the book itself has a few printing errors |

## Example questions

- How much protein is in 100 g of masur dal?
- Which fruit has the most vitamin C?
- Compare chapati and parata.
- Calories in haleem vs biryani?
- If I eat 150 g of spinach, how much iron do I get?
- Dahi mein kitna calcium hai?
- What is the recommended daily iron for a pregnant woman?

*Not medical advice. For health conditions, consult a doctor or dietitian.*
