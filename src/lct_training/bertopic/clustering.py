from ..config import (
    MONGO_HOST,
    MONGO_PORT,
    AUGMENTED_COLLECTION,
    RAW_DB_NAME,
    ZEROSHOT_DICTIONARY_PATH,
)
from .common import (
    vectorizer_model,
    embedding_model,
    representation_model,
    Embedding,
    Representation,
)
from ..util import readlines_protected
from pymongo import MongoClient
from bertopic import BERTopic
from pathlib import Path
from typer import Typer

app = Typer()
mongo_client = MongoClient(MONGO_HOST, MONGO_PORT)


@app.command()
def train(
    save_path: Path = Path("data/models/bertopic"),
    topic_info_save_path: Path = Path("data/topic_info.csv"),
    zeroshot: bool = False,
    zeroshot_path: Path = ZEROSHOT_DICTIONARY_PATH,
    zeroshot_min_similarity: float = 0.7,
    embedding_model_name: Embedding = "default",
    representation_model_name: Representation = "keybert",
    min_topic_size: int = 30,
    collection_name: str = AUGMENTED_COLLECTION,
):
    save_path.parent.mkdir(exist_ok=True, parents=True)
    collection = mongo_client[RAW_DB_NAME][collection_name]
    dataset = list(doc["text"] for doc in collection.find())
    zeroshot_topic_list = readlines_protected(zeroshot_path) if zeroshot else None

    topic_model = BERTopic(
        min_topic_size=min_topic_size,
        vectorizer_model=vectorizer_model(),
        embedding_model=embedding_model[embedding_model_name](),
        representation_model=representation_model[representation_model_name](),
        zeroshot_topic_list=zeroshot_topic_list,
        zeroshot_min_similarity=zeroshot_min_similarity,
        verbose=True,
    )

    topics, probs = topic_model.fit_transform(dataset)
    topic_model.get_topic_info().to_csv(topic_info_save_path)
    topic_model.save(
        save_path,
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=True,
    )


@app.command()
def update_topics(
    load_path: Path,
    topic_info_save_path: Path = Path("data/topic_info.csv"),
    representation_model_name: Representation = "keybert",
    collection_name: str = AUGMENTED_COLLECTION,
):
    collection = mongo_client[RAW_DB_NAME][collection_name]
    dataset = list(doc["text"] for doc in collection.find())
    topic_model = BERTopic.load(load_path)
    topic_model.update_topics(
        dataset,
        representation_model=representation_model[representation_model_name](),
    )
    topic_model.get_topic_info().to_csv(topic_info_save_path)


if __name__ == "__main__":
    app()
