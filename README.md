# PDF RAG with LangGraph

This project reads PDFs from `pdfs/`, chunks the page text, stores embeddings in a local Chroma database, and answers questions through a LangGraph retrieval + generation flow.

## Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

You also need Ollama running locally with these models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

To use different models:

```bash
export OLLAMA_EMBED_MODEL=nomic-embed-text
export OLLAMA_CHAT_MODEL=llama3.2
export RAG_RETRIEVER=semantic_mmr
export RAG_FETCH_K=20
export RAG_MMR_LAMBDA=0.7
```

To enable LangSmith tracing, add these values to `.env`:

```bash
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_token
LANGSMITH_PROJECT=pdf-rag-langgraph
```

## Use

1. Put your 5 PDF files in `pdfs/`.
2. Build the vector database:

```bash
python test.py --ingest
```

3. Ask a question:

```bash
python test.py --ask "What are the main ideas across these PDFs?"
```

The answer includes retrieved source file names and page numbers.

The default retriever is `semantic_mmr`. It retrieves a larger semantic candidate set from Chroma, then applies maximal marginal relevance to pick chunks that are relevant but less repetitive. To compare with plain nearest-neighbor retrieval:

```bash
python test.py --ask "What are the main ideas?" --retriever similarity
python test.py --ask "What are the main ideas?" --retriever semantic_mmr
```

You can also pass LangSmith credentials directly:

```bash
python test.py --ask "What are the main ideas?" \
  --langsmith-api-url "https://api.smith.langchain.com" \
  --langsmith-api-key "your_langsmith_token"
```

## Evaluate

Create an eval JSON file like `eval_questions.example.json`:

```json
[
  {
    "question": "What is Tarun full name?",
    "expected_answer": "The correct answer from the PDF.",
    "relevant_sources": ["Tarun_AIML_Architect.pdf#p1"]
  }
]
```

Run:

```bash
python test.py --eval eval_questions.example.json --top-k 3
```

To compare retrievers:

```bash
python test.py --eval eval_questions.example.json --top-k 3 --retriever similarity
python test.py --eval eval_questions.example.json --top-k 3 --retriever semantic_mmr
```

If LangSmith credentials are configured, each eval case is logged as a LangSmith run and these metrics are attached as feedback scores:

```bash
python test.py --eval eval_questions.example.json --top-k 3 \
  --langsmith-api-url "https://api.smith.langchain.com" \
  --langsmith-api-key "your_langsmith_token"
```

Metrics:

- `precision_at_k`: how many retrieved chunks in the top `k` are relevant.
- `recall_at_k`: how many known relevant chunks were found in the top `k`.
- `factual_accuracy`: LLM-judged score from `0` to `1` comparing the generated answer to the expected answer.
- `hallucination_score`: LLM-judged score from `0` to `1`; lower is better, `0` means fully grounded.

## About Images

The current implementation records when PDF pages contain embedded images and keeps that signal in the searchable page context. For charts, scanned pages, or image-only PDFs, add OCR or vision captioning before ingestion so the image content becomes searchable text.
