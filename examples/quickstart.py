"""Build a graph from the sample biography and ask a multi-hop question (needs ANTHROPIC_API_KEY)."""

from pathlib import Path

from kg_rag import GraphRAG

rag = GraphRAG(hops=2)
rag.add_document("curie.md", Path(__file__).with_name("curie.md").read_text())

for name, degree in rag.kg.top_entities(5):
    print(degree, name)

answer = rag.ask("Where did Marie Curie's husband work?")
print(answer.text)
