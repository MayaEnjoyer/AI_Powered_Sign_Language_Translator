from __future__ import annotations


UKRAINIAN_LABELS: dict[str, str] = {
    "bud_laska": "Будь ласка",
    "dopomoga": "Допомога",
    "dyakuyu": "Дякую",
    "lyubov": "Любов",
    "mama": "Мама",
    "ni": "Ні",
    "privit": "Привіт",
    "tak": "Так",
    "tato": "Тато",
    "ty": "Ти",
    "vibach": "Вибач",
    "ya": "Я",
}


def display_label(label_id: str, fallback: str | None = None) -> str:
    if not label_id:
        return fallback or ""
    return UKRAINIAN_LABELS.get(label_id, fallback or label_id)
