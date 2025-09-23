from gensim.models import HdpModel
from gensim import corpora


def train_hdp(texts) -> HdpModel:
    texts = [text.split() for text in texts]
    dictionary = corpora.Dictionary(texts)
    corpus = [dictionary.doc2bow(doc) for doc in texts]
    hdp = HdpModel(corpus, dictionary.id2token)
    return hdp
