from kg_rag import GraphRAG, KnowledgeGraph, Triple, parse_triples
from kg_rag.cli import main


def test_parse_triples_accepts_lists_and_dicts():
    raw = 'ok {"triples": [["A", "likes", "B"], {"subject": "B", "relation": "owns", "object": "C"}, ["bad"]]}'
    assert parse_triples(raw) == [Triple("A", "likes", "B"), Triple("B", "owns", "C")]
    assert parse_triples("nothing") == []


def test_graph_neighborhood_hops():
    kg = KnowledgeGraph()
    kg.add_chunk("c1", "text", [Triple("A", "knows", "B"), Triple("B", "knows", "C")])
    assert kg.find_entities("Who does a know?") == ["a"]
    assert len(kg.neighborhood(["a"], hops=1)) == 1
    assert len(kg.neighborhood(["a"], hops=2)) == 2


def test_multi_hop_answer_and_reload(tmp_path, fake_llm, doc):
    rag = GraphRAG(fake_llm, hops=2, chunk_chars=60)
    assert rag.add_document("bio.md", doc) == 3
    answer = rag.ask("Where did Marie Curie's husband work?")
    assert "marie curie" in answer.entities
    assert ("Pierre Curie", "worked at", "University of Paris", "bio.md#1") in answer.facts
    assert "[bio.md#1]" in answer.text and '<passage id="bio.md#1">' in fake_llm.prompts[-1]
    rag.save(tmp_path / "graph.json")
    assert GraphRAG.load(tmp_path / "graph.json").kg.chunks == rag.kg.chunks


def test_unknown_entities():
    assert GraphRAG(llm=None).ask("Who is Ada?").text.startswith("No matching entities")


def test_cli_entities(tmp_path, capsys, fake_llm, doc, monkeypatch):
    monkeypatch.setattr("kg_rag.pipeline.ClaudeLLM", lambda: fake_llm)
    (tmp_path / "bio.md").write_text(doc)
    graph = str(tmp_path / "graph.json")
    assert main(["index", str(tmp_path), "-o", graph]) == 0
    assert main(["entities", graph, "-n", "1"]) == 0
    out = capsys.readouterr().out
    assert "3 triples" in out and ("Marie Curie" in out or "Pierre Curie" in out)
