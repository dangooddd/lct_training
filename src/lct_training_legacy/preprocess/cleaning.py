import emoji
import re
from bs4 import BeautifulSoup
from typing import Optional


def clean(text: str) -> str:
    # text = _remove_html(text)
    text = _replace_emojis(text, " ")
    text = _hard_clean(text)
    text = text.lower()
    return text


def _remove_html(text: str) -> str:
    return BeautifulSoup(text, features="html.parser").get_text()


def _remove_links(text: str) -> str:
    text = re.sub(r"[^\s]*\w+\.\w+[^\s]*", " ", text)
    return text


def _replace_emojis(text: str, replace_with: Optional[str] = None) -> str:
    """
    Replaces emoji in a string

    Args:
        text: the text where emojis should be replaced
        replace_with: the string that will replace emojis.
        Defaults to None, in which case emoji will be replaced with
        text, describing it.

    """
    if replace_with:
        return emoji.replace_emoji(text, replace_with)
    return emoji.demojize(text)


def _hard_clean(text: str) -> str:
    """
    Cleans a string by removing all punctuation, numbers and excess whitespace
    """
    text = re.sub(r"[^a-zA-Zа-яА-ЯЁё\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
