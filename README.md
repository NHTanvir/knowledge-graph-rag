# knowledge-graph-rag — Knowledge Graph RAG in Python (Claude + NetworkX)

[![CI](https://github.com/NHTanvir/knowledge-graph-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NHTanvir/knowledge-graph-rag/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**knowledge-graph-rag** is a compact GraphRAG-style library for knowledge graph retrieval-augmented generation (RAG): Claude extracts `(subject, relation, object)` triples from your documents into a NetworkX graph, and questions are answered from the graph neighborhood of the entities they mention — so multi-hop questions ("where did Marie Curie's husband work?") get the connecting facts, with citations back to source passages. It is for developers who want graph RAG they can read in one sitting, without a graph database.

## What is knowledge graph RAG?

Vector RAG retrieves passages that look like the question. Knowledge graph RAG retrieves *connected facts*: entities and the relations between them. That makes it strong at multi-hop and relationship questions, which plain similarity search tends to miss. Microsoft's [GraphRAG](https://github.com/microsoft/graphrag) and HKU's [LightRAG](https://github.com/HKUDS/LightRAG) popularized the approach; this repo keeps the core idea in a few hundred lines.

## How does it work?

1. **Chunk** documents into paragraph groups.
2. **Extract** triples from every chunk with Claude (in parallel), reusing canonical entity names.
3. **Build** a directed NetworkX multigraph; each edge keeps the chunk it came from.
4. **Link** entities named in the question to graph nodes.
5. **Expand** to their k-hop neighborhood and collect facts plus source passages.
6. **Answer** with Claude from those facts, citing `[chunk_id]`.

```mermaid
flowchart LR
    D[Documents] --> C[Chunks]
    C --> E[Claude triple extraction]
    E --> G[(NetworkX graph)]
    Q[Question] --> L[Entity linking]
    L --> G
    G --> N[k-hop facts + passages]
    N --> A[Claude answer with citations]
```

## Quickstart

```bash
pip install git+https://github.com/NHTanvir/knowledge-graph-rag
export ANTHROPIC_API_KEY=sk-ant-...

kg-rag index ./docs -o graph.json        # extract triples into a graph
kg-rag entities graph.json -n 10         # most connected entities
kg-rag ask graph.json "Where did Marie Curie's husband work?"
```

```python
from kg_rag import GraphRAG

rag = GraphRAG(hops=2)                   # Claude (claude-opus-5-5) via ANTHROPIC_API_KEY
rag.add_document("curie.md", open("curie.md").read())
answer = rag.ask("Where did Marie Curie's husband work?")
print(answer.text)                       # "...University of Paris [curie.md#1]."
print(answer.entities, len(answer.facts))
```

## Knowledge graph RAG vs. vector RAG

| | Vector RAG | Knowledge graph RAG (this repo) |
|---|---|---|
| Unit of retrieval | similar text chunks | entities, relations and their source chunks |
| Multi-hop questions | weak (needs both chunks to look similar) | strong (follows edges) |
| Explainability | similarity scores | explicit facts: `A --relation--> B` |
| Index cost | embeddings | one Claude extraction call per chunk |
| Storage | vector DB or matrix | JSON node-link graph |

## Configuration

| Option | Default | Meaning |
|---|---|---|
| `GraphRAG(hops=...)` | `1` | neighborhood radius around question entities |
| `max_facts` | `60` | facts sent to the answer step |
| `chunk_chars` | `1500` | paragraph chunk size for extraction |
| `workers` | `4` | parallel extraction calls |
| `KG_RAG_MODEL` env / `--model` | `claude-opus-5-5` | Claude model |

Extraction runs with `effort="low"`, answers with `effort="medium"`.

## FAQ

**What is GraphRAG?** Retrieval-augmented generation that indexes documents as a knowledge graph of entities and relations and retrieves graph structure (facts, neighborhoods, communities) instead of only similar chunks.

**Do I need Neo4j or a graph database?** No. The graph is an in-memory NetworkX multigraph saved as JSON; that comfortably handles tens of thousands of entities.

**How are entities in my question found?** Graph entity names are matched against the question text (whole words, case-insensitive), longest names first. If nothing matches — aliases like "Madame Curie" — Claude picks the referenced entities from the graph's entity list.

**When should I use knowledge graph RAG instead of vector search?** When questions are about relationships, chains of facts, or "who/what is connected to X" — and when you want to show the facts behind an answer.

**Can I inspect the graph?** Yes: `kg-rag entities graph.json`, or load the JSON with `networkx.node_link_graph`.

## Limitations

- Entity linking is lexical; aliases ("Curie" vs "Marie Curie") are separate nodes unless extraction reuses one name.
- Extraction quality and cost scale with chunk count.
- Local (neighborhood) search only; no community summaries yet.

## Contributing

Issues and pull requests are welcome. Run `pip install -e ".[dev]" && pytest` before opening a PR.

## License

MIT — see [LICENSE](LICENSE).

## Citation

Use GitHub's "Cite this repository" button (see [CITATION.cff](CITATION.cff)).
