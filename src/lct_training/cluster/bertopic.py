from ..config import (
    AUGMENTED_COLLECTION,
    AUGMENTED_TOPIC_COLLECTION,
    BEFORE_AUGMENTATION_COLLECTION,
    CLASSIFICATION_COLLECTION,
    CLEAN_DB_NAME,
    RAW_DB_NAME,
    ZEROSHOT_DICTIONARY_PATH,
    DEFAULT_TOPIC_MODEL_PATH,
)
from .. import mongo_client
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
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary
from tqdm import tqdm
import pandas as pd

app = Typer()


@app.command()
def train(
    save_path: Path = Path("data/models/bertopic"),
    topic_info_save_path: Path = Path("data/topic_info.csv"),
    zeroshot: bool = False,
    zeroshot_path: Path = ZEROSHOT_DICTIONARY_PATH,
    zeroshot_min_similarity: float = 0.7,
    embedding_model_name: Embedding = "jina",
    representation_model_name: Representation = "keybert",
    min_topic_size: int = 30,
    collection_name: str = AUGMENTED_COLLECTION,
    sample_size: float = 1,
):
    save_path.parent.mkdir(exist_ok=True, parents=True)
    collection = mongo_client[RAW_DB_NAME][collection_name]
    df = pd.DataFrame(list(collection.find()))
    df = df.sample(n=int(len(df) * sample_size))
    zeroshot_topic_list = readlines_protected(zeroshot_path) if zeroshot else None

    topic_model = BERTopic(
        min_topic_size=min_topic_size,
        vectorizer_model=vectorizer_model(),
        embedding_model=embedding_model[embedding_model_name](),
        representation_model=representation_model[representation_model_name](),
        zeroshot_topic_list=zeroshot_topic_list,
        zeroshot_min_similarity=zeroshot_min_similarity,
        calculate_probabilities=False,
        low_memory=True,
        verbose=True,
    )

    topic_model.fit(df["text"])
    topic_model.get_topic_info().to_csv(topic_info_save_path)
    topic_model.save(
        save_path,
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=True,
    )


@app.command()
def export_topics_to_mongo(
    load_path: Path = DEFAULT_TOPIC_MODEL_PATH,
    embedding_model_name: Embedding = "jina",
    topic_collection_name: str = AUGMENTED_COLLECTION,
    output_collection_name: str = AUGMENTED_TOPIC_COLLECTION,
):
    topic_collection = mongo_client[RAW_DB_NAME][topic_collection_name]
    output_collection = mongo_client[RAW_DB_NAME][output_collection_name]

    topic_model = BERTopic.load(
        load_path,
        embedding_model=embedding_model[embedding_model_name](),
    )

    df = pd.DataFrame(topic_collection.find())
    topics, _ = topic_model.transform(df["text"])
    df["text"] = topics
    df.rename(columns={"text": "topic"}, inplace=True)
    output_collection.insert_many(df.to_dict("records"))


@app.command()
def create_dataset_for_classification(
    load_path: Path = DEFAULT_TOPIC_MODEL_PATH,
    embedding_model_name: Embedding = "jina",
    label_collection_name: str = AUGMENTED_COLLECTION,
    reference_collection_name: str = BEFORE_AUGMENTATION_COLLECTION,
    output_collection_name: str = CLASSIFICATION_COLLECTION,
):
    label_collection = mongo_client[RAW_DB_NAME][label_collection_name]
    reference_collection = mongo_client[RAW_DB_NAME][reference_collection_name]
    output_collection = mongo_client[CLEAN_DB_NAME][output_collection_name]

    topic_model = BERTopic.load(
        load_path,
        embedding_model=embedding_model[embedding_model_name](),
    )
    topic_model.verbose = False

    zeroshot_list = set(readlines_protected(ZEROSHOT_DICTIONARY_PATH))
    documents = []

    for doc in tqdm(reference_collection.find()):
        id = doc["id"]
        service = doc["service"]
        topics = [
            doc_label["topic"]
            for doc_label in label_collection.find({"id": id, "service": service})
        ]
        valid_topics = [
            (topic if topic < len(zeroshot_list) else -1) for topic in topics
        ]
        documents.append({"text": doc["text"], "topics": valid_topics})

    output_collection.insert_many(documents)


def coherence(documents: list[str], topics: list[list[str]]) -> float:
    tokenized = list(map(str.split, documents))
    dictionary = Dictionary(tokenized)

    cm = CoherenceModel(
        topics=topics,
        texts=tokenized,
        dictionary=dictionary,
        coherence="c_v",
    )
    return cm.get_coherence()


@app.command()
def update_topics(
    load_path: Path = DEFAULT_TOPIC_MODEL_PATH,
    topic_info_save_path: Path = Path("data/topic_info.csv"),
    representation_model_name: Representation = "keybert",
    embedding_model_name: Embedding = "jina",
    collection_name: str = AUGMENTED_COLLECTION,
):
    collection = mongo_client[RAW_DB_NAME][collection_name]
    dataset = list(doc["text"] for doc in collection.find())
    topic_model = BERTopic.load(
        load_path,
        embedding_model=embedding_model[embedding_model_name](),
    )
    topic_model.update_topics(
        dataset,
        representation_model=representation_model[representation_model_name](),
    )
    topic_model.get_topic_info().to_csv(topic_info_save_path)


if __name__ == "__main__":
    app()
