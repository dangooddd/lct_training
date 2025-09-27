import argparse
import logging
import random
from typing import Optional
from pymongo import MongoClient
from pymongo.errors import BulkWriteError
from .cleaning import clean
from .normalization import normalize
from joblib import Parallel, delayed

logging.basicConfig(filename="preprocessing.log", level=logging.INFO)
logger = logging.getLogger(__name__)


class PreprocessParams(argparse.Namespace):
    in_db: str
    in_collection: str
    in_text_field: str
    in_unique_field: str

    out_db: str
    out_collection: str
    out_drop: bool

    random_samples: Optional[int]
    n_workers: int
    store_every: int


parser = argparse.ArgumentParser()
parser.add_argument("--in_db", type=str, default="raw")
parser.add_argument("--in_collection", type=str, default="banki.ru")
parser.add_argument("--in_text_field", type=str, default="text")
parser.add_argument("--in_unique_field", type=str, default="id")

parser.add_argument("--out_db", type=str, default="clean")
parser.add_argument("--out_collection", type=str, default="texts")
parser.add_argument("--out_drop", action="store_true")

parser.add_argument(
    "--random_samples",
    type=int,
    default=5,
    help="If provided the tool will sample N random texts and log them",
)
parser.add_argument("--n_workers", type=int, default=1)
parser.add_argument("--store_every", type=int, default=1_000)
args = PreprocessParams()
parser.parse_args(namespace=args)


client = MongoClient("localhost", 62301)
try:
    client.admin.command("ping")
    logger.info("Mongo is connected")
except Exception as e:
    logger.error(f"Could not connect to mongo: {e}")
    exit(1)

in_db = client[args.in_db]
in_collection = in_db[args.in_collection]

out_db = client[args.out_db]
out_collection = out_db[args.out_collection]
out_collection.create_index(args.in_unique_field, unique=True)

if args.out_drop:
    out_collection.drop()


def process_text(text: str) -> str:
    try:
        text = normalize(clean(text))
        return text
    except Exception as e:
        logger.warning(f"Exception occured while processing test: {e}")
        return ""


existing_ids = [doc[args.in_unique_field] for doc in out_collection.find({})]
total_docs = [
    (doc[args.in_unique_field], doc[args.in_text_field])
    for doc in in_collection.find({args.in_unique_field: {"$nin": existing_ids}})
]
docs_len = len(total_docs)
logger.info(f"Excluding {len(existing_ids)} already processed texts")
assert in_collection.count_documents({}) - len(total_docs) == len(existing_ids)


for batch in range(docs_len // args.store_every + 1):
    batch_start = min(docs_len, batch * args.store_every)
    batch_end = min(docs_len, (batch + 1) * args.store_every)
    docs = total_docs[batch_start:batch_end]

    ids = [doc[0] for doc in docs]
    texts = [doc[1] for doc in docs]

    print(f"Total tasks: {len(texts)}")
    try:
        texts = Parallel(n_jobs=args.n_workers, verbose=1)(
            delayed(process_text)(text) for text in texts
        )
    except KeyboardInterrupt:
        logger.info("Interrupted")
        exit(1)
    except Exception as e:
        logger.error(f"Error happened while processing: {e}")
        exit(1)

    docs = zip(ids, texts)
    docs = [{args.in_unique_field: id, "text": text} for id, text in docs]

    if args.random_samples:
        idxs = random.sample(list(range(args.random_samples)), args.random_samples)
        for i in idxs:
            logger.info(docs[i]["text"])

    try:
        out_collection.insert_many(docs, ordered=False)
    except BulkWriteError as e:
        logger.warning(f"Error when bulk writing: {e}")
