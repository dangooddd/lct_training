import spacy
from spacy.tokens import Token, Doc
from pyaspeller import YandexSpeller


nlp = spacy.load("ru_core_news_sm")
speller = YandexSpeller()


def normalize(text: str) -> str:
    text = _stop_words(text)
    text = _typos(text)
    text = _lemma(text)
    return text


def _stop_words(text: str) -> str:
    tokens: list[Token] = [token.text for token in nlp(text) if not token.is_stop]
    return " ".join(tokens)


def _typos(text: str) -> str:
    text = speller.spelled(text)
    return text


def _lemma(text: str) -> str:
    tokens = [token.lemma_ for token in nlp(text)]
    return " ".join(tokens)
