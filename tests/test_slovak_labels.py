from __future__ import annotations

import pytest

from src.core.labels import SLOVAK_LABELS, UKRAINIAN_LABELS, display_label


def test_slovak_labels_cover_existing_classes_without_cyrillic() -> None:
    assert SLOVAK_LABELS.keys() == UKRAINIAN_LABELS.keys()
    assert all(SLOVAK_LABELS.values())
    assert not any(
        "\u0400" <= character <= "\u04ff"
        for label in SLOVAK_LABELS.values()
        for character in label
    )


def test_slovak_translation_overrides_checkpoint_display_name() -> None:
    assert display_label("dyakuyu", "Дякую", language="sk") == "Ďakujem"
    assert display_label("mene_zvati", "Мене звати", language="sk") == "Volám sa"
    assert display_label("tak", "Так", language="sk") == "Áno"
    assert display_label("c", "С", language="sk") == "S"
    assert display_label("u", "И", language="sk") == "Y"


@pytest.mark.parametrize("language", ["uk", "sk"])
def test_unknown_and_empty_labels_keep_fallback(language: str) -> None:
    assert display_label("custom_sign", "Vlastný posunok", language=language) == "Vlastný posunok"
    assert display_label("custom_sign", language=language) == "custom_sign"
    assert display_label("", "—", language=language) == "—"
    assert display_label("", language=language) == ""


def test_legacy_callers_keep_ukrainian_labels() -> None:
    assert display_label("privit") == "Привіт"
    assert display_label("privit", "Ahoj") == "Привіт"


def test_unsupported_language_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported label language"):
        display_label("privit", language="unknown")
