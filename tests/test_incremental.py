import json

from kg_rag import GraphRAG
from kg_rag.cli import main


def test_update_adds_only_new_files(tmp_path, capsys, fake_llm, monkeypatch):
    monkeypatch.setattr("kg_rag.pipeline.ClaudeLLM", lambda: fake_llm)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Marie Curie was born in Warsaw.")
    graph = str(tmp_path / "graph.json")
    main(["index", str(docs), "-o", graph])
    (docs / "b.md").write_text("Pierre Curie was a professor at the University of Paris.")
    calls_before = len(fake_llm.prompts)
    main(["index", str(docs), "-o", graph, "--update"])
    assert len(fake_llm.prompts) == calls_before + 1
    chunks = GraphRAG.load(graph).kg.chunks
    assert {c.split("#")[0].split("/")[-1] for c in chunks} == {"a.md", "b.md"}
    assert "1 files" in capsys.readouterr().out.splitlines()[-1]
    assert json.loads(open(graph).read())["chunks"]
