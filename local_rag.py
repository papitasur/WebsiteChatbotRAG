from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import requests


BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "files"
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "prithu_homes_knowledge_base"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "qwen3.5:9b")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_CONNECT_TIMEOUT_SECONDS = float(os.environ.get("OLLAMA_CONNECT_TIMEOUT_SECONDS", "10"))
OLLAMA_READ_TIMEOUT_SECONDS = float(os.environ.get("OLLAMA_READ_TIMEOUT_SECONDS", "900"))
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "2048"))
OLLAMA_NUM_PREDICT = int(os.environ.get("OLLAMA_NUM_PREDICT", "192"))
OLLAMA_TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0.2"))
OLLAMA_TOP_K = int(os.environ.get("OLLAMA_TOP_K", "40"))
OLLAMA_TOP_P = float(os.environ.get("OLLAMA_TOP_P", "0.9"))
OLLAMA_REPEAT_PENALTY = float(os.environ.get("OLLAMA_REPEAT_PENALTY", "1.1"))
OLLAMA_THINK = os.environ.get("OLLAMA_THINK", "false").strip().lower() in {"1", "true", "yes", "on"}


def ollama_timeout() -> tuple[float, float]:
    return (OLLAMA_CONNECT_TIMEOUT_SECONDS, OLLAMA_READ_TIMEOUT_SECONDS)


def ollama_options() -> dict[str, Any]:
    return {
        "num_ctx": OLLAMA_NUM_CTX,
        "num_predict": OLLAMA_NUM_PREDICT,
        "temperature": OLLAMA_TEMPERATURE,
        "top_k": OLLAMA_TOP_K,
        "top_p": OLLAMA_TOP_P,
        "repeat_penalty": OLLAMA_REPEAT_PENALTY,
    }


@dataclass(frozen=True)
class Chunk:
    source_file: str
    section_title: str
    chunk_index: int
    content: str

    @property
    def chunk_id(self) -> str:
        return f"{self.source_file}:{self.section_title}:{self.chunk_index}"


def read_markdown_documents(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []

    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(path.name, text))

    if not chunks:
        raise FileNotFoundError(f"No .md files found in {docs_dir}")

    return chunks


def chunk_markdown(source_file: str, text: str, max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_heading = Path(source_file).stem
    current_lines: list[str] = []

    def flush_section() -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))
        current_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            flush_section()
            current_heading = stripped[3:].strip()
            continue
        if stripped.startswith("# "):
            continue
        current_lines.append(line)

    flush_section()

    if not sections:
        sections = [(Path(source_file).stem, text.strip())]

    chunks: list[Chunk] = []
    for heading, body in sections:
        for index, chunk_text in enumerate(split_text(body, max_chars=max_chars, overlap=overlap)):
            content = f"{heading}\n\n{chunk_text}".strip()
            chunks.append(Chunk(source_file=source_file, section_title=heading, chunk_index=index, content=content))

    return chunks


def split_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    if not paragraphs:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_length = 0

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current_parts:
                chunks.append("\n\n".join(current_parts).strip())
                current_parts = []
                current_length = 0

            start = 0
            while start < len(paragraph):
                end = min(len(paragraph), start + max_chars)
                if end < len(paragraph):
                    sentence_break = paragraph.rfind(". ", start, end)
                    if sentence_break > start + 120:
                        end = sentence_break + 1
                    else:
                        word_break = paragraph.rfind(" ", start, end)
                        if word_break > start + 120:
                            end = word_break
                piece = paragraph[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(paragraph):
                    break
                start = max(end - overlap, start + 1)
            continue

        addition_length = len(paragraph) + (2 if current_parts else 0)
        if current_parts and current_length + addition_length > max_chars:
            chunks.append("\n\n".join(current_parts).strip())
            current_parts = [paragraph]
            current_length = len(paragraph)
            continue

        current_parts.append(paragraph)
        current_length += addition_length

    if current_parts:
        chunks.append("\n\n".join(current_parts).strip())

    return [chunk for chunk in chunks if chunk]


def ollama_embed(text: str, model: str = EMBED_MODEL) -> list[float]:
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=ollama_timeout(),
        )
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Ollama embeddings timed out after {OLLAMA_READ_TIMEOUT_SECONDS:.0f}s. "
            f"Try a faster embedding model, reduce input size, or increase OLLAMA_READ_TIMEOUT_SECONDS."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Unable to reach Ollama at {OLLAMA_BASE_URL}. Start Ollama and pull {model}."
        ) from exc
    response.raise_for_status()
    payload = response.json()
    embedding = payload.get("embedding")
    if not isinstance(embedding, list):
        raise ValueError(f"Unexpected embedding payload: {payload}")
    return embedding


def ollama_chat(messages: list[dict[str, str]], model: str = CHAT_MODEL) -> str:
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={"model": model, "messages": messages, "stream": False, "think": OLLAMA_THINK, "options": ollama_options()},
            timeout=ollama_timeout(),
        )
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Ollama chat timed out after {OLLAMA_READ_TIMEOUT_SECONDS:.0f}s. "
            f"qwen3.5:9b may still be slow on this machine; try reducing context or raise OLLAMA_READ_TIMEOUT_SECONDS."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Unable to reach Ollama at {OLLAMA_BASE_URL}. Start Ollama and pull {model}."
        ) from exc
    response.raise_for_status()
    payload = response.json()
    message = payload.get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError(f"Unexpected chat payload: {payload}")
    content = content.strip()
    if not content:
        raise RuntimeError(
            "Ollama returned no visible answer text. Try setting OLLAMA_THINK=false explicitly, "
            "or use a non-reasoning instruct model if this model keeps emitting only hidden reasoning."
        )
    return content


def ollama_chat_stream(messages: list[dict[str, str]], model: str = CHAT_MODEL):
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={"model": model, "messages": messages, "stream": True, "think": OLLAMA_THINK, "options": ollama_options()},
            stream=True,
            timeout=ollama_timeout(),
        )
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Ollama chat timed out after {OLLAMA_READ_TIMEOUT_SECONDS:.0f}s. "
            f"Try reducing num_predict, num_ctx, or raise OLLAMA_READ_TIMEOUT_SECONDS."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Unable to reach Ollama at {OLLAMA_BASE_URL}. Start Ollama and pull {model}."
        ) from exc

    response.raise_for_status()
    emitted_text = False

    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        payload = json.loads(raw_line)
        message = payload.get("message", {})
        content = message.get("content")
        if isinstance(content, str) and content:
            emitted_text = True
            yield content
        if payload.get("done"):
            break

    if not emitted_text:
        raise RuntimeError(
            "Ollama returned no visible answer text. Try setting OLLAMA_THINK=false explicitly, "
            "or switch to a non-reasoning instruct model if this model keeps emitting only hidden reasoning."
        )


class LocalRAG:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=str(PERSIST_DIR))
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

    def rebuild_index(self) -> int:
        chunks = read_markdown_documents(DOCS_DIR)
        self.client.delete_collection(name=COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        ids: list[str] = []

        for chunk in chunks:
            embeddings.append(ollama_embed(chunk.content))
            documents.append(chunk.content)
            metadatas.append(
                {
                    "source_file": chunk.source_file,
                    "section_title": chunk.section_title,
                    "chunk_index": chunk.chunk_index,
                }
            )
            ids.append(chunk.chunk_id)

        self.collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        return len(chunks)

    def ensure_index(self) -> None:
        if self.collection.count() == 0:
            self.rebuild_index()

    def retrieve(self, question: str, top_k: int = 4) -> list[dict[str, Any]]:
        self.ensure_index()
        query_embedding = ollama_embed(question)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        matches: list[dict[str, Any]] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            matches.append(
                {
                    "content": document,
                    "metadata": metadata,
                    "distance": distance,
                }
            )
        return matches

    def answer(self, question: str, top_k: int = 3) -> dict[str, Any]:
        matches = self.retrieve(question, top_k=top_k)
        context = render_context(matches)

        system_prompt = (
            "You are a helpful assistant for an architecture and interior design firm's website. "
            "Answer using only the supplied context. Be concise, accurate, and practical. "
            "If the context does not contain the answer, say you do not know and suggest a human follow-up. "
            "Do not invent pricing, policies, timelines, or services."
        )

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Write a direct customer-facing answer. End with a short 'Sources' line that names the most relevant files."
        )

        answer = ollama_chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        return {"answer": answer, "matches": matches}

    def answer_stream(self, question: str, top_k: int = 3):
        matches = self.retrieve(question, top_k=top_k)
        context = render_context(matches)

        system_prompt = (
            "You are a helpful assistant for an architecture and interior design firm's website. "
            "Answer using only the supplied context. Be concise, accurate, and practical. "
            "If the context does not contain the answer, say you do not know and suggest a human follow-up. "
            "Do not invent pricing, policies, timelines, or services."
        )

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Write a direct customer-facing answer. End with a short 'Sources' line that names the most relevant files."
        )

        for chunk in ollama_chat_stream(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        ):
            yield chunk


def render_context(matches: list[dict[str, Any]]) -> str:
    if not matches:
        return "No matching context found."

    sections: list[str] = []
    for index, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        source_file = metadata.get("source_file", "unknown")
        section_title = metadata.get("section_title", "unknown")
        snippet = match["content"].strip()
        sections.append(f"[{index}] {source_file} :: {section_title}\n{snippet}")
    return trim_text("\n\n".join(sections), max_chars=4500)


def trim_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].rstrip() + "\n\n[Context trimmed]"


def format_sources(matches: list[dict[str, Any]]) -> str:
    if not matches:
        return "No sources available."

    seen: list[str] = []
    for match in matches:
        metadata = match["metadata"]
        label = f"{metadata.get('source_file', 'unknown')} > {metadata.get('section_title', 'unknown')}"
        if label not in seen:
            seen.append(label)
    return "; ".join(seen)


def run_repl(rag: LocalRAG) -> None:
    print("Local RAG ready. Type a question, or 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return

        print("\nAssistant: ", end="", flush=True)
        try:
            for chunk in rag.answer_stream(question):
                print(chunk, end="", flush=True)
        except RuntimeError as exc:
            print(f"\n\n{exc}\n")
            continue

        print("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local RAG chatbot for Prithu Homes markdown knowledge base")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("index", help="Rebuild the Chroma index from the markdown files")

    ask_parser = subparsers.add_parser("ask", help="Ask one question and print the answer")
    ask_parser.add_argument("question", help="Question to answer")

    subparsers.add_parser("chat", help="Run an interactive chat session")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    rag = LocalRAG()

    if args.command == "index":
        chunk_count = rag.rebuild_index()
        print(f"Indexed {chunk_count} chunks from {DOCS_DIR}")
        return 0

    if args.command == "ask":
        result = rag.answer(args.question, top_k=3)
        print(result["answer"])
        print(f"\nSources: {format_sources(result['matches'])}")
        return 0

    run_repl(rag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())