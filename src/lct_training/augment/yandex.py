from pymongo import MongoClient
from ..config import MONGO_HOST, MONGO_PORT, RAW_DB_NAME, BEFORE_AUGMENTATION_COLLECTION
from . import SYSTEM_PROMPT
from .ollama import OLLAMA_AUGMENTED_COLLECTION
from tqdm import tqdm
from pathlib import Path
from typer import Typer
import pandas as pd
import json

AUGMENTED_COLLECTION = OLLAMA_AUGMENTED_COLLECTION
app = Typer()


def write_jsonl(jsonl: list[object], file_path: Path):
    file_path.parent.mkdir(exist_ok=True, parents=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for entry in jsonl:
            json_line = json.dumps(entry, ensure_ascii=False)
            f.write(json_line + "\n")


@app.command()
def mongo_to_yandex(
    common_path: Path = Path("data/common.jsonl"),
    yandex_path: Path = Path("data/yandex_input.jsonl"),
    augmented_collection_name: str = AUGMENTED_COLLECTION,
    before_augmentation_collection_name: str = BEFORE_AUGMENTATION_COLLECTION,
):
    client = MongoClient(MONGO_HOST, MONGO_PORT)
    try:
        client.admin.command("ping")
        print("Connected to MongoDB server")
    except Exception:
        print("Server not available")
        return

    collection = client[RAW_DB_NAME][before_augmentation_collection_name]
    augmented_collection = client[RAW_DB_NAME][augmented_collection_name]

    jsonl_common = []
    jsonl_yandex = []

    for document in tqdm(collection.find()):
        if augmented_collection.find_one({"id": document["id"]}) is None:
            jsonl_common.append({"id": document["id"], "service": document["service"]})
            jsonl_yandex.append(
                {
                    "request": [
                        {"role": "system", "text": SYSTEM_PROMPT},
                        {"role": "user", "text": document["text"]},
                    ]
                }
            )

    write_jsonl(jsonl_common, common_path)
    write_jsonl(jsonl_yandex, yandex_path)


@app.command()
def yandex_to_mongo(
    common_path: Path = Path("data/common.jsonl"),
    yandex_path: Path = Path("data/yandex_output.parquet"),
    collection_name: str = "yandex_augmented",
):
    client = MongoClient(MONGO_HOST, MONGO_PORT)
    try:
        client.admin.command("ping")
        print("Connected to MongoDB server")
    except Exception:
        print("Server not available")
        return

    output = pd.read_parquet(yandex_path)
    common = pd.read_json(common_path, lines=True)
    collection = client[RAW_DB_NAME][collection_name]
    documents = []

    for (_, res), (_, doc) in tqdm(zip(output.iterrows(), common.iterrows())):
        if collection.find_one({"id": doc["id"], "service": doc["service"]}) is None:
            documents.append(
                {
                    "text": res["response"],
                    "id": doc["id"],
                    "service": doc["service"],
                }
            )

    collection.insert_many(documents)


if __name__ == "__main__":
    app()
