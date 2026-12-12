"""Entity-relation knowledge graph backed by NetworkX."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import networkx as nx


def entity_key(name: str) -> str:
    """Normalised node key: lowercase, single spaces."""
    return re.sub(r"\s+", " ", name.strip().lower())


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str


Fact = tuple[str, str, str, str]


class KnowledgeGraph:
    """Directed multigraph of entities; every edge remembers the chunk it came from."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self.chunks: dict[str, str] = {}

    def add_chunk(self, chunk_id: str, text: str, triples: list[Triple]) -> None:
        self.chunks[chunk_id] = text
        for triple in triples:
            subject, obj = entity_key(triple.subject), entity_key(triple.object)
            if not subject or not obj:
                continue
            for key, name in ((subject, triple.subject), (obj, triple.object)):
                if key not in self.graph:
                    self.graph.add_node(key, name=name.strip(), chunks=[])
                if chunk_id not in self.graph.nodes[key]["chunks"]:
                    self.graph.nodes[key]["chunks"].append(chunk_id)
            self.graph.add_edge(subject, obj, relation=triple.relation.strip(), chunk=chunk_id)

    def find_entities(self, text: str) -> list[str]:
        """Entity keys whose names occur in ``text``, longest first."""
        haystack = entity_key(text)
        found = [k for k in self.graph.nodes if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", haystack)]
        return sorted(found, key=len, reverse=True)

    def neighborhood(self, entities: list[str], hops: int = 1) -> list[Fact]:
        """Facts ``(subject, relation, object, chunk_id)`` within ``hops`` of the entities."""
        undirected = self.graph.to_undirected(as_view=True)
        nodes: set[str] = set()
        for entity in entities:
            if entity in self.graph:
                nodes |= set(nx.single_source_shortest_path_length(undirected, entity, cutoff=hops))
        names = nx.get_node_attributes(self.graph, "name")
        return [
            (names[s], data["relation"], names[o], data["chunk"])
            for s, o, data in self.graph.subgraph(nodes).edges(data=True)
        ]

    def top_entities(self, n: int = 20) -> list[tuple[str, int]]:
        """Most connected entities as ``(name, degree)``."""
        ranked = sorted(self.graph.degree, key=lambda item: item[1], reverse=True)[:n]
        return [(self.graph.nodes[key]["name"], degree) for key, degree in ranked]

    def to_json(self) -> str:
        data = nx.node_link_data(self.graph, edges="edges")
        return json.dumps({"graph": data, "chunks": self.chunks})

    @classmethod
    def from_json(cls, raw: str) -> KnowledgeGraph:
        data = json.loads(raw)
        kg = cls()
        kg.graph = nx.node_link_graph(data["graph"], directed=True, multigraph=True, edges="edges")
        kg.chunks = data["chunks"]
        return kg


def to_mermaid(kg: KnowledgeGraph, limit: int = 100) -> str:
    """Mermaid ``flowchart`` of up to ``limit`` edges, ready to paste into Markdown."""
    ids = {key: f"n{i}" for i, key in enumerate(kg.graph.nodes)}
    lines = ["flowchart LR"]
    for s, o, data in list(kg.graph.edges(data=True))[:limit]:
        a, b = kg.graph.nodes[s]["name"].replace('"', "'"), kg.graph.nodes[o]["name"].replace('"', "'")
        relation = data["relation"].replace('"', "'")
        lines.append(f'    {ids[s]}["{a}"] -->|"{relation}"| {ids[o]}["{b}"]')
    return "\n".join(lines)


def write_graphml(kg: KnowledgeGraph, path: str) -> None:
    """GraphML for Gephi, yEd or Cytoscape (list attributes are joined into strings)."""
    graph = kg.graph.copy()
    for _, data in graph.nodes(data=True):
        data["chunks"] = ",".join(data.get("chunks", []))
    nx.write_graphml(graph, path)
