#  MindSpace | AI-Powered Mental Health Support Chatbot

MindSpace is an AI-powered mental health support chatbot that combines conversational AI, Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), and sentiment analysis to provide contextual conversations and relevant self-help resources.

The application integrates Google's Gemini API for response generation, a local DialoGPT fallback, a document-based RAG pipeline, and a RoBERTa sentiment classifier. It also features an interactive admin dashboard for monitoring chatbot activity and visualizing sentiment trends.

##  Key Features

- **AI-Powered Conversations:** Generates contextual responses using Google's Gemini API.
- **Fallback Response Generation:** Uses pretrained DialoGPT-small locally when Gemini is unavailable.
- **Document-Based RAG:** Retrieves relevant information from curated mental health resources using MiniLM embeddings and FAISS.
- **Document Processing:** Supports PDF, HTML, TXT, and Markdown document ingestion.
- **Intelligent Text Chunking:** Splits documents into smaller overlapping chunks for efficient retrieval.
- **RoBERTa Sentiment Analysis:** Classifies user messages into negative, neutral, and positive sentiment categories.
- **Admin Dashboard:** Displays active users, message statistics, average sentiment, and response model usage.
- **Sentiment Visualization:** Uses Chart.js to display sentiment trends over time.
- **RAG Inspector:** Previews retrieved document chunks, metadata, and similarity scores.
- **SQLite Database:** Stores conversation records, generated responses, and sentiment information.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Primary AI Model | Google Gemini API |
| Fallback Language Model | DialoGPT-small |
| Sentiment Analysis | RoBERTa |
| Embedding Model | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Search | FAISS |
| Document Processing | PyMuPDF, BeautifulSoup |
| Text Chunking | LangChain RecursiveCharacterTextSplitter |
| Database | SQLite |
| Data Visualization | Chart.js |
| Testing | Pytest, HTTPX |

##  System Architecture

### 1. AI Response Generation

MindSpace uses a primary and fallback response-generation mechanism.

- **Primary Model:** Gemini API generates contextual responses using the user's message and relevant retrieved knowledge.
- **Fallback Model:** Pretrained DialoGPT-small generates responses locally when Gemini is unavailable.

Both response-generation paths can use the retrieved knowledge context.

### 2. Retrieval-Augmented Generation (RAG)

MindSpace implements a document-based RAG pipeline to retrieve relevant information from curated mental health resources.

**RAG Pipeline:**

1. **Document Ingestion:** Loads PDF, HTML, TXT, and Markdown documents.
2. **Text Extraction:** Extracts textual content from the uploaded or configured resources.
3. **Text Chunking:** Uses LangChain's `RecursiveCharacterTextSplitter` to divide documents into smaller chunks.
4. **Embedding Generation:** Converts text chunks into numerical vector representations using `all-MiniLM-L6-v2`.
5. **Vector Indexing:** Stores normalized embeddings in a FAISS `IndexFlatIP` index.
6. **Similarity Search:** Converts the user's query into an embedding and retrieves relevant document chunks using FAISS.
7. **Context Integration:** Supplies retrieved information to the response-generation model to improve contextual relevance.

**Retrieval Configuration:**

| Parameter | Configuration |
|---|---|
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Store | FAISS |
| Index Type | IndexFlatIP |
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |
| Retrieval Count | Top 3 chunks |
| Similarity Threshold | 0.30 |

The current knowledge base includes curated resources such as WHO's *Doing What Matters in Times of Stress* and NIMH's *Caring for Your Mental Health*.

### 3. RoBERTa Sentiment Analysis

MindSpace uses a pretrained transformer-based RoBERTa model to analyze the sentiment of user messages.

**Model:** `cardiffnlp/twitter-roberta-base-sentiment-latest`

The classifier predicts three sentiment categories:

- Negative
- Neutral
- Positive

The model produces three logits, which are converted into probabilities using the Softmax function.

**Sentiment Score Calculation:**

The application calculates a polarity score using:

`sentiment_score = P(positive) - P(negative)`

The resulting score ranges from -1 to +1.

**Example:**

| Sentiment | Probability |
|---|---:|
| Negative | 0.80 |
| Neutral | 0.15 |
| Positive | 0.05 |

`Sentiment Score = 0.05 - 0.80 = -0.75`

The predicted sentiment label corresponds to the class with the highest probability.

The pretrained model performs local inference without requiring additional model training or fine-tuning.

### 4. Admin Dashboard & Analytics

MindSpace includes an interactive admin dashboard that provides insights into chatbot activity.

**Dashboard Features:**

- Total active users within the last 24 hours.
- Total messages received.
- Average sentiment score.
- Hourly sentiment trends.
- Response-generation model usage.
- Percentage distribution of responses generated by each model.

**Sentiment Analytics:**

The dashboard calculates sentiment averages and trends using RoBERTa-scored messages.

**Chart.js Integration:**

Chart.js is used to create an interactive line chart representing average sentiment scores over time.

- X-axis: Message timestamps.
- Y-axis: Average sentiment score (-1 to +1).
- Tooltips: Display individual sentiment trend values.
- Automatic refresh: Dashboard analytics refresh periodically.

### 5. RAG Inspector

The admin dashboard includes a dedicated RAG Inspector for examining the retrieval process.

It provides:

- Preview of retrieved document chunks.
- Source document metadata.
- Similarity scores for retrieved chunks.
- RAG ON/OFF response comparison.

The retrieval preview allows administrators to inspect retrieved information independently of response generation.

The RAG ON/OFF comparison generates separate Gemini responses to examine how retrieved context influences response generation.

## 🔄 Application Workflow

1. User submits a message through the chatbot interface.
2. FastAPI receives and processes the request.
3. RoBERTa analyzes the sentiment of the message.
4. The application checks its safety handling before proceeding with normal retrieval.
5. The RAG pipeline converts the query into an embedding.
6. FAISS retrieves the most relevant document chunks.
7. Retrieved context is supplied to Gemini for response generation.
8. If Gemini is unavailable, the application uses the local DialoGPT fallback.
9. The generated response and sentiment information are stored in SQLite.
10. The chatbot displays the response to the user.
11. The admin dashboard retrieves stored analytics and visualizes chatbot activity.

## 🗄️ Database

MindSpace uses SQLite to maintain conversation records and analytics data.

The `messages` table stores information including:

- User identifier
- User message
- Generated chatbot response
- Sentiment score
- Sentiment label
- Sentiment model
- Message timestamp

The stored records are used to calculate dashboard statistics, sentiment trends, and response-generation model usage.

##  API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the chatbot interface |
| POST | `/chat` | Processes user messages and generates responses |
| GET | `/admin` | Serves the admin dashboard |
| GET | `/admin/stats` | Retrieves dashboard analytics |
| GET | `/admin/rag-preview` | Previews retrieved RAG information |
| POST | `/admin/rag-compare` | Compares responses with RAG enabled and disabled |

### Chat API Response

The `/chat` endpoint returns relevant response and sentiment information, including:

- `sentiment_score`
- `sentiment_model`
- `sentiment_label`
- `sentiment_probabilities`

##  Installation & Setup

### Prerequisites

- Python
- VS Code
- Google Gemini API Key

### 1. Clone the Repository

```bash
git clone https://github.com/suman2711kumari/ChatBot.git
cd ChatBot
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Install the core dependencies:

```bash
python -m pip install -r requirements.txt
```

Install the additional dependencies for the RAG pipeline and RoBERTa:

```bash
python -m pip install -r requirements-rag-embeddings.txt
python -m pip install -r requirements-roberta.txt
```

For the local DialoGPT fallback:

```bash
python -m pip install -r requirements-local.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_available_gemini_model
```

### 5. Run the Application

```bash
python main2.py
```

### 6. Access the Application

| Interface | URL |
|---|---|
| Chatbot | http://127.0.0.1:8000/ |
| Admin Dashboard | http://127.0.0.1:8000/admin |

## 🧪 Testing

Run the test suite using:

```bash
python -m pip install pytest httpx
python -m pytest -q tests
```

The test suite covers application functionality and uses mocked AI inference components where appropriate.

##  References

- [Google Gemini API](https://ai.google.dev/)
- [Hugging Face RoBERTa Model](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [LangChain](https://python.langchain.com/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Chart.js](https://www.chartjs.org/)

---

##  Author

**Suman Kumari**

B.Tech | Computer Science & Engineering (AIML)

[GitHub Profile](https://github.com/suman2711kumari)

**MindSpace** | AI • NLP • Retrieval-Augmented Generation
