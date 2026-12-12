from kg_rag import GraphRAG, KnowledgeGraph, Triple


class LinkingLLM:
    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        if "<entities>" in prompt:
            return 'The question means ["Marie Curie", "Nobody"]'
        return "Answer [c1]"


def test_alias_question_is_linked_by_claude():
    rag = GraphRAG(LinkingLLM())
    rag.kg = KnowledgeGraph()
    rag.kg.add_chunk("c1", "Marie Curie was born in Warsaw.", [Triple("Marie Curie", "born in", "Warsaw")])
    answer = rag.ask("Where was Madame Curie born?")
    assert answer.entities == ["marie curie"]
    assert answer.facts == [("Marie Curie", "born in", "Warsaw", "c1")]
