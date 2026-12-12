"""GraphRAG-style pipeline: build the graph from documents, answer from entity neighborhoods."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .extract import extract_triples
from .graph import Fact, KnowledgeGraph
from .llm import LLM, ClaudeLLM

ANSWER_SYSTEM = (
    "Answer using only the knowledge graph facts and source passages provided. "
    "Cite passages inline as [chunk_id]. If they do not contain the answer, say so instead of guessing."
)


@dataclass
class Answer:
    text: str
    entities: list[str] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)


def split_paragraphs(text: str, max_chars: int = 1500) -> list[str]:
    """Pack paragraphs into chunks of at most ~``max_chars`` characters."""
    chunks, buffer = [], ""
    for paragraph in (p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()):
        if buffer and len(buffer) + len(paragraph) > max_chars:
            chunks.append(buffer)
            buffer = paragraph
        else:
            buffer = f"{buffer}\n\n{paragraph}" if buffer else paragraph
    return chunks + [buffer] if buffer else chunks


class GraphRAG:
    """Extract triples with Claude, store them in a graph, answer from k-hop neighborhoods."""

    def __init__(
        self,
        llm: LLM | None = None,
        *,
        hops: int = 1,
        max_facts: int = 60,
        chunk_chars: int = 1500,
        workers: int = 4,
    ) -> None:
        self._llm = llm
        self.chunk_chars = chunk_chars
        self.hops = hops
        self.max_facts = max_facts
        self.workers = workers
        self.kg = KnowledgeGraph()

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = ClaudeLLM()
        return self._llm

    def add_document(self, doc_id: str, text: str) -> int:
        """Chunk a document, extract triples per chunk in parallel; returns triples added."""
        chunks = {f"{doc_id}#{i}": c for i, c in enumerate(split_paragraphs(text, self.chunk_chars))}
        with ThreadPoolExecutor(self.workers) as pool:
            results = pool.map(lambda c: extract_triples(self.llm, c), chunks.values())
            total = 0
            for (chunk_id, chunk), triples in zip(chunks.items(), results):
                self.kg.add_chunk(chunk_id, chunk, triples)
                total += len(triples)
        return total

    def retrieve(self, question: str) -> tuple[list[str], list[Fact]]:
        entities = self.kg.find_entities(question)
        return entities, self.kg.neighborhood(entities, self.hops)[: self.max_facts]

    def ask(self, question: str) -> Answer:
        """Answer from the facts around entities named in the question, citing source chunks."""
        entities, facts = self.retrieve(question)
        if not facts:
            return Answer("No matching entities in the knowledge graph.", entities, [])
        fact_lines = "\n".join(f"- {s} --{r}--> {o} [{c}]" for s, r, o, c in facts)
        chunk_ids = list(dict.fromkeys(f[3] for f in facts))[:8]
        passages = "\n\n".join(f'<passage id="{c}">\n{self.kg.chunks[c]}\n</passage>' for c in chunk_ids)
        prompt = f"<facts>\n{fact_lines}\n</facts>\n\n{passages}\n\nQuestion: {question}"
        return Answer(self.llm.complete(ANSWER_SYSTEM, prompt, effort="medium"), entities, facts)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.kg.to_json())

    @classmethod
    def load(cls, path: str | Path, llm: LLM | None = None, **options) -> GraphRAG:
        rag = cls(llm, **options)
        rag.kg = KnowledgeGraph.from_json(Path(path).read_text())
        return rag
