from collections import defaultdict
from typer import Typer
from .config import (
    DEFAULT_SENTIMENT_MODEL_PATH,
    DEFAULT_TOPIC_MODEL_PATH,
    ZEROSHOT_DICTIONARY_PATH,
    AUGMENTED_COLLECTION,
    AUGMENTED_TOPIC_COLLECTION,
    CLASSIFICATION_COLLECTION,
    BEFORE_AUGMENTATION_COLLECTION,
    RAW_DB_NAME,
    CLEAN_DB_NAME,
)
from . import mongo_client
from .cluster.common import embedding_model, vectorizer_model, Embedding
from .util import readlines_protected
from bertopic import BERTopic
from transformers import pipeline
from tqdm import tqdm
import pandas as pd
import torch

app = Typer()


@app.command()
def export_pieces(
    sentiment_model_pretrain: str = DEFAULT_SENTIMENT_MODEL_PATH,
    bertopic_embedding_model_name: Embedding = "jina",
    bertopic_min_topic_size: int = 300,
    bertopic_fit_sample_size: float = 0.5,
    bertopic_zeroshot_min_similarity: float = 0.75,
    topic_collection_name: str = AUGMENTED_COLLECTION,
    output_collection_name: str = AUGMENTED_TOPIC_COLLECTION,
    override: bool = False,
):
    topic_collection = mongo_client[RAW_DB_NAME][topic_collection_name]
    output_collection = mongo_client[RAW_DB_NAME][output_collection_name]
    df = pd.DataFrame(topic_collection.find())

    zeroshot_topic_list = readlines_protected(ZEROSHOT_DICTIONARY_PATH)
    assert len(zeroshot_topic_list) > 0

    topic_model = BERTopic(
        min_topic_size=bertopic_min_topic_size,
        vectorizer_model=vectorizer_model(),
        embedding_model=embedding_model[bertopic_embedding_model_name](),
        zeroshot_topic_list=zeroshot_topic_list,
        zeroshot_min_similarity=bertopic_zeroshot_min_similarity,
        calculate_probabilities=False,
        low_memory=True,
        verbose=True,
    )

    sentiment_model = pipeline(
        "sentiment-analysis",
        model=sentiment_model_pretrain,
        truncation=True,
        batch_size=64,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )  # ty: ignore

    sentiments = sentiment_model(df["text"].to_list())
    df["sentiment"] = [sentiment["label"] for sentiment in sentiments]
    df["sentiment_score"] = [sentiment["score"] for sentiment in sentiments]

    topic_model.fit(df["text"].sample(n=int(len(df) * bertopic_fit_sample_size)))
    topics, _ = topic_model.transform(df["text"])
    df["topic"] = topics

    if override:
        output_collection.drop()

    output_collection.insert_many(df.to_dict("records"))


@app.command()
def merge_pieces(
    reference_collection_name: str = BEFORE_AUGMENTATION_COLLECTION,
    pieces_collection_name: str = AUGMENTED_TOPIC_COLLECTION,
    merged_collection_name: str = CLASSIFICATION_COLLECTION,
):
    reference_collection = mongo_client[RAW_DB_NAME][reference_collection_name]
    pieces_collection = mongo_client[RAW_DB_NAME][pieces_collection_name]
    merged_collection = mongo_client[CLEAN_DB_NAME][merged_collection_name]
    to_output = []

    zeroshot_topic_list = readlines_protected(ZEROSHOT_DICTIONARY_PATH)
    assert len(zeroshot_topic_list) > 0

    for doc in tqdm(reference_collection.find()):
        id = doc["id"]
        service = doc["service"]
        text = doc["text"]
        topics = defaultdict(lambda: defaultdict(int))

        for piece in pieces_collection.find({"id": id, "service": service}):
            topic = piece["topic"] if piece["topic"] < len(zeroshot_topic_list) else -1
            topics[topic][piece["sentiment"]] += piece["sentiment_score"]

        document = {
            "id": id,
            "service": service,
            "text": text,
            "topics": [],
            "sentiments": [],
        }

        for topic, sentiments in topics.items():
            sentiment = max(sentiments, key=sentiments.get)
            document["topics"].append(topic)
            document["sentiments"].append(sentiment)

        to_output.append(document)

    merged_collection.insert_many(to_output)


if __name__ == "__main__":
    app()
