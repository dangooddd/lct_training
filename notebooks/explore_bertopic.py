# %%
from bertopic import BERTopic
from sklearn.datasets import fetch_20newsgroups

docs = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))["data"]

topic_model = BERTopic()
topics, probs = topic_model.fit_transform(docs)

print(topic_model.get_topic_info())
print(topic_model.get_topic(0))  # первые слова в теме 0

# %%
print(len(topics))
print(len(docs))
print(probs.shape)
print(topic_model.get_topic(topics[1]))
