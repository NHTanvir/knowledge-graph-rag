import json

import pytest

TRIPLES = {
    "Marie Curie": [["Marie Curie", "born in", "Warsaw"], ["Marie Curie", "married", "Pierre Curie"]],
    "Pierre Curie": [["Pierre Curie", "worked at", "University of Paris"]],
}


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        self.prompts.append(prompt)
        if "<facts>" in prompt:
            return "Pierre Curie worked at the University of Paris [bio.md#1]."
        found = [t for marker, triples in TRIPLES.items() if f"{marker} was" in prompt for t in triples]
        return json.dumps({"triples": found})


@pytest.fixture
def fake_llm():
    return FakeLLM()


DOC = "Marie Curie was born in Warsaw and married Pierre Curie.\n\nPierre Curie was a professor at the University of Paris."


@pytest.fixture
def doc():
    return DOC
