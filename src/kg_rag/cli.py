"""Command line: ``kg-rag index|ask|entities``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .llm import ClaudeLLM
from .graph import to_mermaid, write_graphml
from .pipeline import GraphRAG

SUFFIXES = {".md", ".markdown", ".txt", ".rst"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kg-rag", description="Knowledge graph RAG with Claude.")
    parser.add_argument("--model", help="Claude model id (default: claude-opus-5-5)")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="extract a knowledge graph from files or folders")
    index.add_argument("paths", nargs="+")
    index.add_argument("-o", "--output", default="graph.json")
    ask = sub.add_parser("ask", help="answer a question from the graph")
    ask.add_argument("graph")
    ask.add_argument("question")
    entities = sub.add_parser("entities", help="list the most connected entities")
    entities.add_argument("graph")
    entities.add_argument("-n", type=int, default=20)
    export = sub.add_parser("export", help="export the graph as Mermaid or GraphML")
    export.add_argument("graph")
    export.add_argument("--format", choices=["mermaid", "graphml"], default="mermaid")
    export.add_argument("-o", "--output", help="output file (Mermaid prints to stdout by default)")
    args = parser.parse_args(argv)
    llm = ClaudeLLM(args.model) if args.model else None

    if args.command == "index":
        rag = GraphRAG(llm)
        files = [f for p in map(Path, args.paths) for f in (sorted(p.rglob("*")) if p.is_dir() else [p])]
        files = [f for f in files if f.is_file() and f.suffix.lower() in SUFFIXES]
        triples = sum(rag.add_document(str(f), f.read_text(encoding="utf-8")) for f in files)
        rag.save(args.output)
        print(f"{len(files)} files -> {triples} triples, {rag.kg.graph.number_of_nodes()} entities -> {args.output}")
        return 0

    rag = GraphRAG.load(args.graph, llm)
    if args.command == "entities":
        for name, degree in rag.kg.top_entities(args.n):
            print(f"{degree:4d}  {name}")
        return 0
    if args.command == "export":
        if args.format == "graphml":
            write_graphml(rag.kg, args.output or "graph.graphml")
            print(f"wrote {args.output or 'graph.graphml'}")
        elif args.output:
            Path(args.output).write_text(to_mermaid(rag.kg))
        else:
            print(to_mermaid(rag.kg))
        return 0
    answer = rag.ask(args.question)
    print(answer.text)
    print(f"\n{len(answer.facts)} facts from entities: {', '.join(answer.entities) or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
