"""spaCy named entity extraction for journalists, people, and organisations."""

from collections import Counter

import pandas as pd
import spacy

_nlp = None


def _get_nlp():
    """Return the spaCy en_core_web_sm model (loaded once)."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def extract_entities(df: pd.DataFrame) -> dict:
    """Extract top PERSON and ORG entities from article titles."""
    nlp = _get_nlp()
    persons: Counter = Counter()
    orgs: Counter = Counter()

    for title in df["title"]:
        doc = nlp(title)
        for ent in doc.ents:
            if ent.label_ == "PERSON" and len(ent.text) > 3:
                persons[ent.text] += 1
            elif ent.label_ == "ORG" and len(ent.text) > 2:
                orgs[ent.text] += 1

    return {
        "top_persons": persons.most_common(15),
        "top_orgs": orgs.most_common(15),
    }
