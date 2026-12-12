import networkx as nx

from kg_rag import KnowledgeGraph, Triple
from kg_rag.graph import to_mermaid, write_graphml


def make_graph():
    kg = KnowledgeGraph()
    kg.add_chunk("c1", "text", [Triple("Ada Lovelace", "worked with", "Charles Babbage")])
    return kg


def test_mermaid_export():
    text = to_mermaid(make_graph())
    assert text.splitlines()[0] == "flowchart LR"
    assert 'n0["Ada Lovelace"] -->|"worked with"| n1["Charles Babbage"]' in text


def test_graphml_export(tmp_path):
    path = tmp_path / "g.graphml"
    write_graphml(make_graph(), str(path))
    graph = nx.read_graphml(path)
    assert graph.nodes["ada lovelace"]["chunks"] == "c1"
