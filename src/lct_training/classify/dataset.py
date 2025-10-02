from typer import Typer
from ..config import (
    DEFAULT_SENTIMENT_MODEL_PATH,
    DEFAULT_TOPIC_MODEL_PATH,
    AUGMENTED_COLLECTION,
    AUGMENTED_TOPIC_COLLECTION,
    RAW_DB_NAME,
    CLEAN_DB_NAME,
)
from .. import mongo_client
from ..cluster.common import embedding_model, Embedding
from bertopic import BERTopic
from transformers import pipeline
from pathlib import Path
import pandas as pd
import torch

app = Typer()


@app.command()
def export_pieces(
    bertopic_model_path: Path = DEFAULT_TOPIC_MODEL_PATH,
    sentiment_model_pretrain: str = DEFAULT_SENTIMENT_MODEL_PATH,
    embedding_model_name: Embedding = "jina",
    topic_collection_name: str = AUGMENTED_COLLECTION,
    output_collection_name: str = AUGMENTED_TOPIC_COLLECTION,
):
    topic_collection = mongo_client[RAW_DB_NAME][topic_collection_name]
    output_collection = mongo_client[RAW_DB_NAME][output_collection_name]
    df = pd.DataFrame(topic_collection.find())

    topic_model = BERTopic.load(
        bertopic_model_path,
        embedding_model=embedding_model[embedding_model_name](),
    )

    sentiment_model = pipeline(
        "sentiment-analysis",
        model=sentiment_model_pretrain,
        truncation=True,
        batch_size=64,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    sentiments = sentiment_model(df["text"].to_list())
    df["sentiment"] = [sentiment["label"] for sentiment in sentiments]
    df["sentiment_score"] = [sentiment["score"] for sentiment in sentiments]

    topics, _ = topic_model.transform(df["text"])
    df["topic"] = topics

    output_collection.insert_many(df.to_dict("records"))


if __name__ == "__main__":
    app()
