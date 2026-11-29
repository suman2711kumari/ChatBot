# MindSpace | Mental health support chatbot

FastAPI + JavaScript + Gemini API + document-based RAG (MiniLM + FAISS) + SQLite/Chart.js,
with an optional local DialoGPT response fallback and optional RoBERTa
sentiment inference. This is a **non-clinical student demonstration**, not
therapy, a depression diagnosis or validated crisis-risk assessment.

## Main components

- **Generation:** Gemini API (subject to provider's pricing, quota and privacy
  terms), or optional local pretrained DialoGPT-small when Gemini fails.
- **Retrieval:** PDF, HTML, TXT and Markdown documents are parsed, split into
  overlapping chunks, embedded with `sentence-transformers/all-MiniLM-L6-v2`,
  and indexed in a local FAISS vector store. Relevant chunks are attached as
  optional Gemini context; the API exposes `rag_info` diagnostics and an admin
  RAG Inspector.
- **Sentiment:** VADER's compound lexicon score by default. Optional
  three-class RoBERTa with a separately defined polarity score. These do **not**
  measure mental health, depression, distress or user satisfaction.
- **Analytics:** last 24h message count, distinct users, generator usage,
  and a sentiment trend that **never averages different models together**.

## Run in VS Code (Windows)

```powershell
# If the virtual environment already exists, activate it instead:
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Install document parsing, chunking, MiniLM and FAISS dependencies:
python -m pip install -r requirements-rag-embeddings.txt
# Download sources, chunk, embed and build the local vector index:
python ingest_documents.py
# Only for optional local DialoGPT fallback:
python -m pip install -r requirements-local.txt
# First-time setup only: Copy-Item .env.example .env
python main2.py
```

Set `GEMINI_API_KEY` in your local `.env`, and confirm your accessible
`GEMINI_MODEL`.  Visit
http://127.0.0.1:8000/ for chat, http://127.0.0.1:8000/admin for analytics.

The admin page and stats API are **not password protected**. SQLite stores
chat messages as plaintext, and Gemini receives messages when enabled.
**Use fictional data locally**. Do not deploy for real patient use or collect
private conversations without consent/security/access controls.


## Document-based RAG pipeline

Document ingestion and query-time retrieval are separate steps.

Run `python ingest_documents.py` after installing `requirements-rag-embeddings.txt`. The script downloads the seed sources listed in `knowledge/sources.json` into `knowledge/documents/`. You can also place PDF, HTML, TXT or Markdown documents in that folder.

PyMuPDF extracts PDF text page by page and BeautifulSoup extracts the main HTML content. LangChain's `RecursiveCharacterTextSplitter` creates 1,000-character chunks with 200-character overlap while preserving source metadata such as title, publisher, filename, URL and page number.

`sentence-transformers/all-MiniLM-L6-v2` embeds each chunk on CPU. FAISS `IndexFlatIP` stores normalized vectors; for normalized vectors, inner product is equivalent to cosine similarity. The index and chunk metadata are saved under `knowledge/vector_store/`, which is ignored by Git because it can be rebuilt.

At query time, `rag.py` embeds the user's query with the same MiniLM model, searches FAISS and returns up to three chunks above `RAG_MIN_SIMILARITY` (default `0.30`). `main2.py` attaches retrieved passages to Gemini's prompt. Crisis handling runs before retrieval; the DialoGPT fallback is not described as grounded in retrieved passages.

Rebuild from documents already present locally with `python ingest_documents.py --local-only`. Refresh the seed downloads with `python ingest_documents.py --force-download`.

## How to enable OPTIONAL RoBERTa sentiment

```powershell
python -m pip install -r requirements-roberta.txt
```

In your local `.env` file, set:

```text
SENTIMENT_BACKEND=roberta
```

Start `python main2.py`. RoBERTa runs locally on CPU with pretrained
`cardiffnlp/twitter-roberta-base-sentiment-latest`. No model training,
GPU or paid API is required for sentiment inference. The first request
downloads/loads weights (~500 MB download), and CPU inference may be slow,
especially with the optional DialoGPT fallback on an 8 GB laptop. For a
lighter default set `SENTIMENT_BACKEND=vader`.

If RoBERTa can't load/run, that message explicitly falls back to VADER:
its API output and stored `sentiment_model` indicate the actual backend.
Model errors also appear in server logs. Normal app startup does not
download RoBERTa automatically.

### Exactly how the score is calculated

The pretrained transformer encoder represents the whole message using
learned contextual features. Its classification head produces **three
logits** for `negative`, `neutral`, and `positive`. Hugging Face's
`pipeline("text-classification", top_k=None)` applies **Softmax**:

```text
P(class i) = exp(logit[i]) / sum(exp(all three logits))

sentiment_score = P(positive) - P(negative)

Illustrative probabilities:
negative=0.80, neutral=0.15, positive=0.05
sentiment_score = 0.05 - 0.80 = -0.75
```

The chosen class label is the one with maximum probability; its polarity
score lies in [-1, +1]. Near zero may also mean positive/negative
uncertainty or mixed sentiment rather than neutral wording. Model outputs
are not calibrated measures of emotion or mental health. **RoBERTa's
probability-difference score is not interchangeable with VADER's compound.**

`POST /chat` returns `sentiment_score`, `sentiment_model`,
`sentiment_label` and `sentiment_probabilities` (null for VADER). The
database stores the score, label and actual sentiment backend per message.
Existing VADER sentiment records are safely tagged VADER during schema
migration. Old `depression_score` data is left alone.

### Separate analytics in the admin dashboard

The dashboard's **Sentiment model** dropdown lets you choose which model's
records feed the average and the trend. It never averages VADER and
RoBERTa together. If there are no messages scored with the selected
model in the previous 24h, those metrics are empty. The counts of users,
messages and response engines still include *all* message records.

The API defaults to the model configured in `.env` or you can select
`GET /admin/stats?sentiment_model=vader` or
`GET /admin/stats?sentiment_model=roberta`. The additional
`sentiment_message_count` indicates how many message scores contributed.


### Compare VADER and RoBERTa (optional experiment)

```powershell
# Lightweight VADER baseline only
python evaluate_sentiment_threeclass.py --dataset tweet_eval --limit 90

# With RoBERTa (uses cached model weights if available)
python evaluate_sentiment_threeclass.py --dataset tweet_eval --models roberta --limit 90

# Chat-style, hand-authored examples
python evaluate_sentiment_threeclass.py --dataset challenges --models roberta
```

User-reported results:

| Model | TweetEval accuracy (90) | Authored chat examples (36) |
| --- | ---: | ---: |
| VADER | 55.56% | 94.44% |
| RoBERTa (three-class) | 68.89% | 100% |

The authored examples are **not** an independent benchmark. RoBERTa was
fine-tuned on TweetEval's training set, giving it an in-domain advantage
on its held-out TweetEval tests. Tweet sentiment differs from emotional
support conversations. None of these results establishes clinical
reliability or overall real-world performance.

- https://github.com/cardiffnlp/tweeteval
- https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest

## RAG Inspector

The independent `/admin` page includes a RAG Inspector that previews
retrieved source summaries and similarity scores without a Gemini call
or conversation logging. The optional RAG ON/OFF comparison performs
**two Gemini API requests** when explicitly clicked, so it can consume
free API quota; only use fictional prompts. This does not prove one
answer is more correct than the other. No reference links are appended
automatically to chat bubbles.

The safety backstop recognizes some explicit self-harm phrases but is
**not a validated detector**. It is independent of the sentiment score.

## Tests

```powershell
python -m pip install pytest httpx
python -m pytest -q tests
```

The tests mock Gemini, DialoGPT and optional RoBERTa inference;
real pretrained model weights are not needed for unit tests. Verify
a real chat request, dashboard model selector and actual cached model
on your local Windows laptop before demoing to interviewers.



## Two-day interview study focus

For the sentiment classifier, only study **RoBERTa** as the transformer:
tokenization, transformer encoder and self-attention, classifier logits,
softmax, and `sentiment_score = P(positive) - P(negative)`. This repo uses
a pretrained model: **no transformer training or fine-tuning was performed**.

VADER is a fast lexicon-based comparison and an automatic fallback if
RoBERTa cannot load. You only need its basic definition and why it
can misread context, not an additional deep-learning tutorial.

Gemini generates responses; optional pretrained DialoGPT is the separate
response-generation fallback. TF-IDF is the default RAG retriever.
