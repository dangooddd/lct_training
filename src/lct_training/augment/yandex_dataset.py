from pymongo import MongoClient
from ..config import MONGO_HOST, MONGO_PORT
from . import SYSTEM_PROMPT
from tqdm import tqdm
from pathlib import Path
from typer import Typer
import json

BEFORE_DATASET = "before_llm"
AFTER_DATASET = "after_llm"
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
    yandex_path: Path = Path("data/yandex.jsonl"),
):
    client = MongoClient(MONGO_HOST, MONGO_PORT)
    try:
        client.admin.command("ping")
        print("Connected to MongoDB server")
    except Exception:
        print("Server not available")
        return

    before_collection = client["raw"][BEFORE_DATASET]
    after_collection = client["raw"][AFTER_DATASET]

    jsonl_common = []
    jsonl_yandex = []

    for document in tqdm(before_collection.find()):
        if after_collection.find_one({"id": document["id"]}) is None:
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
def yandex_to_mongo():
    pass


if __name__ == "__main__":
    app()
