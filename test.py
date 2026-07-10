from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Union, TypedDict

import chromadb
import fitz
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from langsmith import Client, tracing_context
from langsmith.run_helpers import trace
from dotenv import load_dotenv


load_dotenv()


PDF_DIR = Path("pdfs")
DB_DIR = Path("chroma_db")
COLLECTION_NAME = "pdf_rag"
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "pdf-rag-langgraph")
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", ""))


class RagState(TypedDict):
    question: str
    context: List[Document]
    answer: str


def load_pdf_documents(pdf_dir: Path = PDF_DIR) -> List[Document]:
    documents: List[Document] = []
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDFs found in {pdf_dir.resolve()}. Create the folder and add your 5 PDF files."
        )

    for pdf_path in pdf_paths:
        with fitz.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                images = page.get_images(full=True)
                image_note = ""

                if images:
                    image_note = (
                        f"\n\n[Image metadata: this page contains {len(images)} embedded "
                        "image(s). Use the surrounding page text as the searchable image context.]"
                    )

                if text or image_note:
                    documents.append(
                        Document(
                            page_content=f"{text}{image_note}",
                            metadata={
                                "source": str(pdf_path),
                                "file_name": pdf_path.name,
                                "page": page_index,
                                "image_count": len(images),
                            },
                        )
                    )

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=180,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def embedding_function():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    class ChromaEmbeddingFunction:
        def name(self) -> str:
            return f"ollama-{EMBED_MODEL}"

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return embeddings.embed_documents(texts)

        def embed_query(self, text: Union[str, List[str]] = "", **kwargs) -> Union[List[float], List[List[float]]]:
            text = kwargs.get("input", text)
            if isinstance(text, list):
                return self.embed_documents(text)
            return embeddings.embed_query(text)

        def __call__(self, input: List[str]) -> List[List[float]]:
            return self.embed_documents(input)

    return ChromaEmbeddingFunction()


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def ingest_pdfs() -> None:
    docs = split_documents(load_pdf_documents())
    collection = get_collection()

    existing = collection.get(include=[])
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    collection.add(
        ids=[f"{doc.metadata['file_name']}:p{doc.metadata['page']}:c{i}" for i, doc in enumerate(docs)],
        documents=[doc.page_content for doc in docs],
        metadatas=[doc.metadata for doc in docs],
    )

    print(f"Ingested {len(docs)} chunks from {len(list(PDF_DIR.glob('*.pdf')))} PDF file(s).")
    print(f"Vector store saved at: {DB_DIR.resolve()}")


def retrieve_documents(question: str, top_k: int = DEFAULT_TOP_K) -> List[Document]:
    collection = get_collection()
    results = collection.query(query_texts=[question], n_results=top_k)

    return [
        Document(page_content=text, metadata=metadata)
        for text, metadata in zip(results["documents"][0], results["metadatas"][0])
    ]


def retrieve(state: RagState) -> RagState:
    context = retrieve_documents(state["question"], DEFAULT_TOP_K)
    return {"question": state["question"], "context": context, "answer": ""}


def generate(state: RagState) -> RagState:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You answer questions using only the supplied PDF context. "
                "Cite sources as file name and page number. If the answer is not in the context, say so.",
            ),
            (
                "human",
                "Question:\n{question}\n\nPDF context:\n{context}",
            ),
        ]
    )
    model = ChatOllama(model=CHAT_MODEL, temperature=0)
    chain = prompt | model
    answer = chain.invoke(
        {
            "question": state["question"],
            "context": format_context(state["context"]),
        }
    )
    return {**state, "answer": answer.content}


def format_context(docs: List[Document]) -> str:
    blocks = []
    for doc in docs:
        source = doc.metadata.get("file_name", doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "?")
        blocks.append(f"Source: {source}, page {page}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def source_id(doc: Document) -> str:
    return f"{doc.metadata.get('file_name')}#p{doc.metadata.get('page')}"


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if k <= 0:
        return 0.0
    retrieved_at_k = retrieved_ids[:k]
    relevant = set(relevant_ids)
    hits = sum(1 for item in retrieved_at_k if item in relevant)
    return hits / k


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    retrieved_at_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    hits = len(retrieved_at_k.intersection(relevant))
    return hits / len(relevant)


def judge_answer(question: str, answer: str, expected_answer: str, context: List[Document]) -> Dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict RAG evaluator. Return only valid JSON with keys "
                "factual_accuracy, hallucination_score, and reason. "
                "factual_accuracy must be a number from 0 to 1 comparing the answer to the expected answer. "
                "hallucination_score must be a number from 0 to 1 where 0 means fully grounded in context "
                "and 1 means mostly unsupported or invented.",
            ),
            (
                "human",
                "Question:\n{question}\n\nExpected answer:\n{expected_answer}\n\n"
                "Model answer:\n{answer}\n\nRetrieved context:\n{context}",
            ),
        ]
    )
    model = ChatOllama(model=CHAT_MODEL, temperature=0)
    response = (prompt | model).invoke(
        {
            "question": question,
            "expected_answer": expected_answer,
            "answer": answer,
            "context": format_context(context),
        }
    )

    try:
        parsed = json.loads(response.content)
    except json.JSONDecodeError:
        parsed = {
            "factual_accuracy": 0.0,
            "hallucination_score": 1.0,
            "reason": f"Judge did not return valid JSON: {response.content}",
        }

    return {
        "factual_accuracy": float(parsed.get("factual_accuracy", 0.0)),
        "hallucination_score": float(parsed.get("hallucination_score", 1.0)),
        "reason": parsed.get("reason", ""),
    }


def log_eval_feedback(client: Client, run_id: str, result: Dict[str, Any]) -> None:
    metrics = {
        "precision_at_k": result["precision_at_k"],
        "recall_at_k": result["recall_at_k"],
        "factual_accuracy": result["factual_accuracy"],
        "hallucination_score": result["hallucination_score"],
    }

    for key, score in metrics.items():
        client.create_feedback(
            run_id=run_id,
            key=key,
            score=score,
            comment=result.get("reason", "") if key in {"factual_accuracy", "hallucination_score"} else None,
        )


def evaluate_case(case: Dict[str, Any], top_k: int, langsmith_client: Union[Client, None] = None) -> Dict[str, Any]:
    question = case["question"]
    expected_answer = case.get("expected_answer", "")
    relevant_ids = case.get("relevant_sources", [])

    def run_eval() -> Dict[str, Any]:
        context = retrieve_documents(question, top_k)
        answer_state = generate({"question": question, "context": context, "answer": ""})
        retrieved_ids = [source_id(doc) for doc in context]
        judge = judge_answer(question, answer_state["answer"], expected_answer, context)

        return {
            "question": question,
            "answer": answer_state["answer"],
            "retrieved_sources": retrieved_ids,
            "expected_answer": expected_answer,
            "relevant_sources": relevant_ids,
            "precision_at_k": precision_at_k(retrieved_ids, relevant_ids, top_k),
            "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, top_k),
            **judge,
        }

    if not langsmith_client:
        return run_eval()

    with tracing_context(
        client=langsmith_client,
        enabled=True,
        project_name=LANGSMITH_PROJECT,
        tags=["pdf-rag", "eval"],
        metadata={"top_k": top_k, "collection": COLLECTION_NAME},
    ):
        with trace(
            "pdf_rag_eval_case",
            run_type="chain",
            inputs={"question": question, "expected_answer": expected_answer, "relevant_sources": relevant_ids},
            client=langsmith_client,
            project_name=LANGSMITH_PROJECT,
            tags=["pdf-rag", "eval-case"],
            metadata={"top_k": top_k},
        ) as run_tree:
            result = run_eval()
            run_tree.add_outputs(result)
            run_tree.end(outputs=result)

    log_eval_feedback(langsmith_client, str(run_tree.id), result)
    return result


def evaluate(
    eval_file: Path,
    top_k: int,
    langsmith_api_url: str = "",
    langsmith_api_key: str = "",
) -> None:
    cases = json.loads(eval_file.read_text())
    if not isinstance(cases, list):
        raise ValueError("Eval file must contain a JSON list of test cases.")

    langsmith_client = get_langsmith_client(langsmith_api_url, langsmith_api_key)
    results = [evaluate_case(case, top_k, langsmith_client) for case in cases]
    total = len(results) or 1
    summary = {
        "cases": len(results),
        "precision_at_k": sum(item["precision_at_k"] for item in results) / total,
        "recall_at_k": sum(item["recall_at_k"] for item in results) / total,
        "factual_accuracy": sum(item["factual_accuracy"] for item in results) / total,
        "hallucination_score": sum(item["hallucination_score"] for item in results) / total,
    }

    print(json.dumps({"summary": summary, "results": results}, indent=2))
    if langsmith_client:
        print(f"\nLangSmith eval metrics sent as feedback to project: {LANGSMITH_PROJECT}")
    else:
        print("\nLangSmith eval feedback skipped. Set LANGSMITH_ENDPOINT and LANGSMITH_API_KEY to enable it.")


def build_graph():
    workflow = StateGraph(RagState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()


graph = build_graph()


def get_langsmith_client(api_url: str = "", api_key: str = "") -> Union[Client, None]:
    api_url = api_url or os.getenv("LANGSMITH_ENDPOINT", "")
    api_key = api_key or os.getenv("LANGSMITH_API_KEY", "")

    if not api_url or not api_key:
        return None

    return Client(api_url=api_url, api_key=api_key)


def ask(question: str, langsmith_api_url: str = "", langsmith_api_key: str = "") -> None:
    langsmith_client = get_langsmith_client(langsmith_api_url, langsmith_api_key)
    trace = (
        tracing_context(
            client=langsmith_client,
            enabled=True,
            project_name=LANGSMITH_PROJECT,
            tags=["pdf-rag", "langgraph", "ollama"],
            metadata={"collection": COLLECTION_NAME, "chat_model": CHAT_MODEL, "embed_model": EMBED_MODEL},
        )
        if langsmith_client
        else nullcontext()
    )

    with trace:
        result = graph.invoke(
            {"question": question, "context": [], "answer": ""},
            config={"run_name": "pdf_rag_question"},
        )

    print("\nAnswer:\n")
    print(result["answer"])
    print("\nRetrieved sources:\n")
    for doc in result["context"]:
        print(f"- {doc.metadata.get('file_name')} page {doc.metadata.get('page')}")

    if langsmith_client:
        print(f"\nLangSmith trace sent to project: {LANGSMITH_PROJECT}")
    else:
        print("\nLangSmith tracing skipped. Set LANGSMITH_ENDPOINT and LANGSMITH_API_KEY to enable it.")


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF RAG with LangGraph, Chroma, and Ollama.")
    parser.add_argument("--ingest", action="store_true", help="Read PDFs from ./pdfs and rebuild Chroma.")
    parser.add_argument("--ask", type=str, help="Ask a question against the ingested PDFs.")
    parser.add_argument("--eval", type=Path, help="Evaluate questions from a JSON file.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of retrieved chunks for RAG/eval.")
    parser.add_argument("--langsmith-api-url", type=str, default="", help="LangSmith API URL.")
    parser.add_argument("--langsmith-api-key", type=str, default="", help="LangSmith API token.")
    args = parser.parse_args()

    if args.ingest:
        ingest_pdfs()
    elif args.eval:
        evaluate(args.eval, args.top_k, args.langsmith_api_url, args.langsmith_api_key)
    elif args.ask:
        ask(args.ask, args.langsmith_api_url, args.langsmith_api_key)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
