from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary


def coherence(documents: list[str], topics: list[list[str]]) -> float:
    tokenized = list(map(str.split, documents))
    dictionary = Dictionary(tokenized)

    cm = CoherenceModel(
        topics=topics,
        texts=tokenized,
        dictionary=dictionary,
        coherence="c_v",
    )
    return cm.get_coherence()
