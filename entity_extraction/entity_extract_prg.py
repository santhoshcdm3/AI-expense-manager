import spacy

_NLP = None


def get_model(model_path: str = "expense_custom_model"):
    """Load and cache the trained spaCy model."""
    global _NLP
    if _NLP is None:
        _NLP = spacy.load(model_path)
    return _NLP


def extract_expense_entities(text: str, model_path: str = "expense_custom_model") -> dict[str, list[str]]:
    """Extract entities from expense text grouped by label."""
    nlp = get_model(model_path)
    doc = nlp(text)

    entities: dict[str, list[str]] = {}
    for ent in doc.ents:
        entities.setdefault(ent.label_, []).append(ent.text)

    return entities


if __name__ == "__main__":
    sample = "i have spend 14034 mobile for Subasri in hdfc through credit card on today and paid santhosh"
    print(extract_expense_entities(sample))