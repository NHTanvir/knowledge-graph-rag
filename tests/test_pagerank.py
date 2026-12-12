from kg_rag import KnowledgeGraph, Triple


def test_facts_near_the_question_entity_come_first():
    kg = KnowledgeGraph()
    kg.add_chunk("c1", "t", [Triple("Hub", "links", f"Leaf{i}") for i in range(5)])
    kg.add_chunk("c2", "t", [Triple("Ada", "met", "Hub"), Triple("Ada", "wrote", "Notes")])
    facts = kg.neighborhood(["ada"], hops=2)
    assert len(facts) == 7
    assert {facts[0][0], facts[0][2]} <= {"Ada", "Hub", "Notes"}
    assert facts[0][0] == "Ada" and facts[1][0] == "Ada"
