from __future__ import annotations


UKRAINIAN_LABELS: dict[str, str] = {
    "a": "А",
    "bud_laska": "Будь ласка",
    "c": "С",
    "ce": "Це",
    "diplomova_robota": "Дипломна робота",
    "dopomoga": "Допомога",
    "dyakuyu": "Дякую",
    "i": "І",
    "k": "К",
    "lyubov": "Любов",
    "m": "М",
    "mama": "Мама",
    "mene_zvati": "Мене звати",
    "moja": "Моя",
    "ni": "Ні",
    "privit": "Привіт",
    "programnogo_zabezpecenna": "Програмного забезпечення",
    "rozrobnik": "Розробник",
    "tak": "Так",
    "tato": "Тато",
    "ty": "Ти",
    "u": "И",
    "vibach": "Вибач",
    "vitau": "Вітаю",
    "ya": "Я",
}


SLOVAK_LABELS: dict[str, str] = {
    "a": "A",
    "bud_laska": "Prosím",
    "c": "S",
    "ce": "Toto",
    "diplomova_robota": "Diplomová práca",
    "dopomoga": "Pomoc",
    "dyakuyu": "Ďakujem",
    "i": "I",
    "k": "K",
    "lyubov": "Láska",
    "m": "M",
    "mama": "Mama",
    "mene_zvati": "Volám sa",
    "moja": "Moja",
    "ni": "Nie",
    "privit": "Ahoj",
    "programnogo_zabezpecenna": "Softvéru",
    "rozrobnik": "Vývojár",
    "tak": "Áno",
    "tato": "Ocko",
    "ty": "Ty",
    "u": "Y",
    "vibach": "Prepáč",
    "vitau": "Vitajte",
    "ya": "Ja",
}


def display_label(
    label_id: str,
    fallback: str | None = None,
    *,
    language: str = "uk",
) -> str:
    """Localize presentation only; model class IDs remain unchanged.

    Existing dataset tools keep Ukrainian labels unless Slovak is requested.
    The legacy IDs ``c`` and ``u`` represent Ukrainian letters С and И,
    rendered as Latin S and Y respectively in the Slovak output.
    """
    if language == "sk":
        labels = SLOVAK_LABELS
    elif language == "uk":
        labels = UKRAINIAN_LABELS
    else:
        raise ValueError(f"Unsupported label language: {language}")
    if not label_id:
        return fallback or ""
    return labels.get(label_id, fallback or label_id)
