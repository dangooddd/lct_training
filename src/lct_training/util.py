from pymongo.database import Database
from tqdm import tqdm
from pathlib import Path


def merge_collections(
    source_left: str,
    source_right: str,
    destination: str,
    fields: list[str],
    db: Database,
):
    db[destination].insert_many(db[source_left].find())
    data = []

    for document in tqdm(db[source_right].find()):
        query = {}
        for field in fields:
            query[field] = document[field]

        if db[source_left].find_one(query) is None:
            data.append(document)

    db[destination].insert_many(data)


def readlines_protected(file_path: Path):
    try:
        with open(file_path, "r") as file:
            return file.readlines()
    except Exception:
        return []
