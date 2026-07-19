import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "eleven_madison_park_data.txt"


@dataclass
class SourceChunk:
    title: str
    url: str
    content: str
    score: float


class ElevenMadisonRAG:
    def __init__(self) -> None:
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.index_name = os.getenv("PINECONE_INDEX_NAME", "eleven-madison-park")
        self.namespace = os.getenv("PINECONE_NAMESPACE", "emp-site-data")
        self.embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.embedding_dimension = int(os.getenv("PINECONE_DIMENSION", "1536"))
        self.pinecone_cloud = os.getenv("PINECONE_CLOUD", "aws")
        self.pinecone_region = os.getenv("PINECONE_REGION", "us-east-1")

        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")
        if not self.pinecone_api_key:
            raise RuntimeError("PINECONE_API_KEY is missing. Add it to your .env file.")
        if not DATA_FILE.exists():
            raise RuntimeError(f"Missing data file: {DATA_FILE}")

        self.openai_client = OpenAI(api_key=self.openai_api_key)
        self.pinecone = Pinecone(api_key=self.pinecone_api_key)
        self.index = self._get_or_create_index()
        self._ensure_indexed()

    def _get_or_create_index(self) -> Any:
        index_list = self.pinecone.list_indexes()
        if hasattr(index_list, "names"):
            existing_indexes = set(index_list.names())
        else:
            existing_indexes = {
                index["name"] if isinstance(index, dict) else index.name
                for index in index_list
            }

        if self.index_name not in existing_indexes:
            self.pinecone.create_index(
                name=self.index_name,
                dimension=self.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=self.pinecone_cloud,
                    region=self.pinecone_region,
                ),
            )

            while not self._index_is_ready():
                time.sleep(1)

        return self.pinecone.Index(self.index_name)

    def _index_is_ready(self) -> bool:
        description = self.pinecone.describe_index(self.index_name)
        status = description.get("status", {}) if isinstance(description, dict) else description.status
        return bool(status.get("ready") if isinstance(status, dict) else status.ready)

    def _ensure_indexed(self) -> None:
        stats = self.index.describe_index_stats()
        namespaces = stats.get("namespaces", {}) if isinstance(stats, dict) else stats.namespaces
        namespace_stats = namespaces.get(self.namespace, {})
        vector_count = (
            namespace_stats.get("vector_count", 0)
            if isinstance(namespace_stats, dict)
            else namespace_stats.vector_count
        )
        if vector_count:
            return

        chunks = self._load_chunks()
        vectors = []
        for chunk in chunks:
            embedding = self._embed(chunk["content"])
            vectors.append(
                {
                    "id": chunk["id"],
                    "values": embedding,
                    "metadata": {
                        "title": chunk["title"],
                        "url": chunk["url"],
                        "content": chunk["content"],
                    },
                }
            )

        for start in range(0, len(vectors), 50):
            self.index.upsert(vectors=vectors[start : start + 50], namespace=self.namespace)

    def _load_chunks(self) -> list[dict[str, str]]:
        raw_text = DATA_FILE.read_text(encoding="utf-8")
        source_blocks = [
            block.strip()
            for block in raw_text.split("---END OF SOURCE---")
            if block.strip()
        ]

        chunks: list[dict[str, str]] = []
        for block in source_blocks:
            title, url, content = self._parse_source_block(block)
            for chunk_index, chunk_text in enumerate(self._split_text(content)):
                digest = hashlib.sha256(f"{url}-{chunk_index}-{chunk_text}".encode("utf-8")).hexdigest()[:20]
                chunks.append(
                    {
                        "id": digest,
                        "title": title,
                        "url": url,
                        "content": chunk_text,
                    }
                )

        if not chunks:
            raise RuntimeError("No chunks were created from the data file.")
        return chunks

    def _parse_source_block(self, block: str) -> tuple[str, str, str]:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        url = "Local source"
        title = "Eleven Madison Park"
        content_lines: list[str] = []

        for line in lines:
            if line.startswith("Source:"):
                url = line.replace("Source:", "", 1).strip()
            elif line.startswith("Title:"):
                title = line.replace("Title:", "", 1).strip()
            elif line.startswith("Content:"):
                content_lines.append(line.replace("Content:", "", 1).strip())
            else:
                content_lines.append(line)

        return title, url, " ".join(content_lines).strip()

    def _split_text(self, text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
        words = text.split()
        chunks: list[str] = []
        current: list[str] = []
        current_length = 0

        for word in words:
            if current and current_length + len(word) + 1 > chunk_size:
                chunks.append(" ".join(current))
                overlap_words: list[str] = []
                overlap_length = 0
                for previous_word in reversed(current):
                    if overlap_length + len(previous_word) + 1 > overlap:
                        break
                    overlap_words.insert(0, previous_word)
                    overlap_length += len(previous_word) + 1
                current = overlap_words
                current_length = overlap_length

            current.append(word)
            current_length += len(word) + 1

        if current:
            chunks.append(" ".join(current))

        return chunks

    def _embed(self, text: str) -> list[float]:
        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )
        return response.data[0].embedding

    def _retrieve(self, question: str, top_k: int = 4) -> list[SourceChunk]:
        query_embedding = self._embed(question)
        result = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            namespace=self.namespace,
        )

        matches = result.get("matches", []) if isinstance(result, dict) else result.matches
        chunks: list[SourceChunk] = []
        for match in matches:
            metadata = match.get("metadata", {}) if isinstance(match, dict) else match.metadata
            score = match.get("score", 0.0) if isinstance(match, dict) else match.score
            chunks.append(
                SourceChunk(
                    title=metadata.get("title", "Eleven Madison Park"),
                    url=metadata.get("url", "Local source"),
                    content=metadata.get("content", ""),
                    score=float(score or 0.0),
                )
            )
        return chunks

    def answer(self, question: str) -> dict[str, Any]:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Please enter a question.")

        chunks = self._retrieve(clean_question)
        context = "\n\n".join(
            f"Source {index + 1}: {chunk.title} ({chunk.url})\n{chunk.content}"
            for index, chunk in enumerate(chunks)
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful restaurant Q&A assistant for Eleven Madison Park. "
                    "Answer only from the provided context. If the context does not contain "
                    "the answer, say you do not know from the provided restaurant data. "
                    "Keep answers concise, accurate, and friendly."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {clean_question}",
            },
        ]

        completion = self.openai_client.chat.completions.create(
            model=self.chat_model,
            messages=messages,
        )
        answer_text = completion.choices[0].message.content or ""

        return {
            "answer": answer_text.strip(),
            "sources": [
                {
                    "title": chunk.title,
                    "url": chunk.url,
                    "snippet": chunk.content[:320],
                    "score": round(chunk.score, 4),
                }
                for chunk in chunks
            ],
        }
