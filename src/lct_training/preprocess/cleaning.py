import emoji
import re
from bs4 import BeautifulSoup


def clean(text: str):
    text = _remove_html(text)
    text = _replace_emojis(text)
    text = _hard_clean(text)
    text = text.lower()
    return text


def _remove_html(text: str) -> str:
    return BeautifulSoup(text).get_text()


def _replace_emojis(text: str) -> str:
    return emoji.demojize(text)


def _hard_clean(text: str) -> str:
    """
    Cleans a string by removing all punctuation, numbers and excess whitespace
    """
    text = re.sub(r"[^a-zA-Zа-яА-ЯЁё\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
