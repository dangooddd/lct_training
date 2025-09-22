# %%
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

df = pd.read_csv("../data/cleaned_texts.csv")
df.head()
# %%
tfidf_vectorizer = TfidfVectorizer()
texts = df["text"].dropna()

# %%

tfidf_vectorizer = tfidf_vectorizer.fit(texts)
tfidf = tfidf_vectorizer.transform(texts)

# %%
from lct_training.topic_modeling.metrics import coherence

words = tfidf_vectorizer.get_feature_names_out()


def nmf_topics(tfidf, words, num_topics: int) -> list[list[str]]:
    """
    Returns:
        sorted list of topics in descending relevance
    """
    nmf_model = NMF(
        n_components=num_topics,
        random_state=42,
        max_iter=1000,
    )
    nmf_model = nmf_model.fit(tfidf)

    topics = []
    for idx, topic in enumerate(nmf_model.components_):
        top_words = [words[i] for i in topic.argsort()[::-1]]
        topics.append(top_words)
    return topics


topics = nmf_topics(tfidf, words, 30)

# %%
n_top_words = 7

print("\n".join((", ".join(topic[:n_top_words])) for topic in topics))
print(coherence(texts, topics))

# %%
# search for optimal number of topics

n_topics = [10, 15, 20, 25, 30, 35, 40, 45]
