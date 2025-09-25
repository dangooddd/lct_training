from .preprocess import remove_html, replace_emojis, remove_links
from ..config import (
    MONGO_HOST,
    MONGO_PORT,
    RAW_DB_NAME,
)
from pymongo import MongoClient
from pathlib import Path
from tqdm import tqdm
from typer import Typer
import pandas as pd
import logging

BANKI_COLLECTION_NAME = "banki.ru"
SRAVNI_COLLECTION_NAME = "sravni.ru"


def _create_dataset_from_banki(client: MongoClient):
    collection = client[RAW_DB_NAME][BANKI_COLLECTION_NAME]
    dataset = []

    for document in tqdm(collection.find(), desc="Clean banki dataset..."):
        text = document["text"]
        text = remove_html(text)
        text = replace_emojis(text, " ")
        text = remove_links(text)
        dataset.append(
            {
                "text": text,
                "id": document["id"],
                "service": BANKI_COLLECTION_NAME,
            }
        )

    return dataset


def _create_dataset_from_sravni(client: MongoClient):
    collection = client[RAW_DB_NAME][SRAVNI_COLLECTION_NAME]
    dataset = []

    for document in tqdm(collection.find(), desc="Clean sravni dataset..."):
        text = document["text"]
        text = remove_html(text)
        text = replace_emojis(text, " ")
        text = remove_links(text)
        dataset.append(
            {
                "text": text,
                "id": document["id"],
                "service": SRAVNI_COLLECTION_NAME,
            }
        )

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


if __name__ == "__main__":
    app = Typer()

    @app.command()
    def csv(path_to_export: Path):
        dataset = create_dataset_from_raw()
        path_to_export.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(dataset)
        df.to_csv(path_to_export)

    @app.command()
    def mongo(name_to_export: str):
        client = MongoClient(MONGO_HOST, MONGO_PORT)
        dataset = create_dataset_from_raw()
        collection = client[RAW_DB_NAME][name_to_export]
        collection.insert_many(dataset)
        print(client[RAW_DB_NAME].list_collection_names())

    app()
