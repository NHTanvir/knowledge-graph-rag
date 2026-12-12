from kg_rag.cli import main


def test_ask_hops_reaches_second_degree(tmp_path, capsys, fake_llm, doc, monkeypatch):
    monkeypatch.setattr("kg_rag.pipeline.ClaudeLLM", lambda: fake_llm)
    (tmp_path / "bio.md").write_text(doc)
    graph = str(tmp_path / "graph.json")
    main(["index", str(tmp_path), "-o", graph])
    capsys.readouterr()
    main(["ask", graph, "Tell me about Warsaw", "--hops", "1"])
    one_hop = capsys.readouterr().out
    main(["ask", graph, "Tell me about Warsaw", "--hops", "2"])
    two_hops = capsys.readouterr().out
    assert "1 facts" in one_hop and "2 facts" in two_hops
