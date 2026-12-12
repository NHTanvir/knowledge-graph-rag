"""Claude-based (subject, relation, object) triple extraction."""

from __future__ import annotations

import json
import re

from .graph import Triple
from .llm import LLM

SYSTEM = "You extract knowledge graph triples from text."
PROMPT = """Extract the factual relationships in the text as (subject, relation, object) triples.
Use short canonical entity names (people, organizations, places, products, concepts) and short
verb-phrase relations. Reuse the exact same name for the same entity.

<text>
{text}
</text>

Reply with only JSON: {{"triples": [["Marie Curie", "won", "Nobel Prize in Physics"]]}}"""


def parse_triples(raw: str) -> list[Triple]:
    """Read ``{"triples": [[s, r, o], ...]}`` from a reply, skipping malformed rows."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return []
    try:
        rows = json.loads(match.group(0)).get("triples", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    triples = []
    for row in rows:
        if isinstance(row, dict):
            row = [row.get("subject"), row.get("relation"), row.get("object")]
        if isinstance(row, list) and len(row) == 3 and all(isinstance(x, str) and x.strip() for x in row):
            triples.append(Triple(*(x.strip() for x in row)))
    return triples


def extract_triples(llm: LLM, text: str) -> list[Triple]:
    return parse_triples(llm.complete(SYSTEM, PROMPT.format(text=text), effort="low", max_tokens=8000))
