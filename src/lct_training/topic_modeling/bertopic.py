from ..preprocess.cleaning import _remove_html, _replace_emojis, _remove_links
from ..config import (
    MONGO_HOST,
    MONGO_PORT,
    RAW_DB_NAME,
    BANKI_COLLECTION_NAME,
    SRAVNI_COLLECTION_NAME,
)
from pymongo import MongoClient
from bertopic import BERTopic
from bertopic.representation import (
    KeyBERTInspired,
    PartOfSpeech,
    MaximalMarginalRelevance,
)
from hdbscan import HDBSCAN
from umap import UMAP
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
import nltk
import logging
import re


def _create_dataset_from_banki(client: MongoClient):
    collection = client[RAW_DB_NAME][BANKI_COLLECTION_NAME]
    dataset = []

    for document in collection.find():
        text = document["text"]
        text = _remove_html(text)
        text = _replace_emojis(text, " ")
        text = _remove_links(text)
        dataset.append(text)

    return dataset


def _create_dataset_from_sravni(client: MongoClient):
    collection = client[RAW_DB_NAME][SRAVNI_COLLECTION_NAME]
    dataset = []

    for document in collection.find():
        text = document["text"]
        text = _remove_html(text)
        text = _replace_emojis(text, " ")
        text = _remove_links(text)
        dataset.append(text)

    return dataset


def create_dataset_from_raw():
    client = MongoClient(MONGO_HOST, MONGO_PORT)
    try:
        client.admin.command("ping")
        logging.info("Mongo connected")
    except Exception as e:
        logging.error(f"Error connecting mongo: {e}")

    dataset = []
    dataset.extend(_create_dataset_from_banki(client))
    dataset.extend(_create_dataset_from_sravni(client))
    return dataset


def train():
    dataset = create_dataset_from_raw()
    nltk.download("stopwords")
    russian_stopwords = stopwords.words("russian")
    english_stopwords = stopwords.words("english")

    # representation_model = {
    #     "Diverse": MaximalMarginalRelevance(diversity=1, top_n_words=5),
    #     "POS": PartOfSpeech(model="ru_core_news_md", top_n_words=6),
    #     "Main": KeyBERTInspired(top_n_words=4),
    # }
    # hdbscan_model = HDBSCAN(min_cluster_size=10, p=1)
    # umap_model = UMAP(n_neighbors=4, n_components=10, min_dist=0.0, metric="cosine")
    kmeans_model = KMeans(n_clusters=70)
    representation_model = MaximalMarginalRelevance(diversity=0.85, top_n_words=6)

    vectorizer_model = CountVectorizer(
        ngram_range=(1, 2),
        stop_words=russian_stopwords + english_stopwords,
        max_df=0.8,
        preprocessor=lambda x: re.sub(r"\d+", "", x),
    )

    topic_model = BERTopic(
        embedding_model="all-mpnet-base-v2",
        min_topic_size=20,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        hdbscan_model=kmeans_model,
    )

    topics, probs = topic_model.fit_transform(dataset)

    print(topic_model.get_topic_info())
    topic_model.get_topic_info().to_csv("data/topic_info.csv")

    for text, topic in zip(dataset[:10], topics[:10]):
        print(text, topic_model.get_topic(topic))


if __name__ == "__main__":
    train()
