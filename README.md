# Eleven Madison Park Q&A Bot

FastAPI chatbot version of the Module 7 Eleven Madison Park RAG lab. It uses OpenAI for embeddings/chat and Pinecone as the vector database.

## Setup

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Create your local `.env`:

```bash
cp .env.example .env
```

3. Add your keys to `.env`:

```bash
OPENAI_API_KEY=...
PINECONE_API_KEY=...
```

The app will create a Pinecone serverless index named `eleven-madison-park` if it does not exist. On the first question/startup it indexes `eleven_madison_park_data.txt`; later runs reuse the same namespace.

## Run

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 in your browser.

## API

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the menu options and prices?"}'
```
