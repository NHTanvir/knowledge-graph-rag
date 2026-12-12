"""Knowledge graph RAG: Claude-extracted triples in a NetworkX graph, graph-grounded answers."""

from .extract import extract_triples, parse_triples
from .graph import KnowledgeGraph, Triple
from .llm import LLM, ClaudeLLM
from .pipeline import Answer, GraphRAG, split_paragraphs

__version__ = "0.1.0"

__all__ = [
    "LLM",
    "Answer",
    "ClaudeLLM",
    "GraphRAG",
    "KnowledgeGraph",
    "Triple",
    "extract_triples",
    "parse_triples",
    "split_paragraphs",
]
