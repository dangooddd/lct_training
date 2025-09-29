from .config import (
    MONGO_HOST,
    MONGO_PORT,
    AUGMENTED_COLLECTION,
    RAW_DB_NAME,
    BEFORE_AUGMENTATION_COLLECTION,
)
from pymongo import MongoClient
from bertopic import BERTopic
from pathlib import Path
from bertopic.representation import OpenAI, KeyBERTInspired
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
from typer import Typer
from typing import Literal
from sentence_transformers import SentenceTransformer
import openai
import nltk
import re

app = Typer()
mongo_client = MongoClient(MONGO_HOST, MONGO_PORT)
openai_client = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
representation_model = {
    "keybert": KeyBERTInspired(top_n_words=8),
    "ollama": OpenAI(openai_client, model="gemma3:12b"),
}
nltk.download("stopwords")
russian_stopwords = stopwords.words("russian")
english_stopwords = stopwords.words("english")
custom_stopwords = [
    "Отзыв",
    "отзыва",
    "отзыв",
    "отзыве",
    "Анализ",
    "анализ",
    "описание",
    "query",
    "Газпромбанке",
    "Газпромбанка",
    "Газпромбанк",
    "Клиент",
    "Клиента",
    "Клиенту",
    "Клиентка",
    "клиент",
    "фигурирующими",
    "банк",
    "банком",
    "банку",
]
vectorizer_model = CountVectorizer(
    ngram_range=(1, 2),
    stop_words=russian_stopwords + english_stopwords + custom_stopwords,
    max_df=0.9,
    preprocessor=lambda x: re.sub(r"\d+", "", x),
)
# embedding_model = SentenceTransformer("deepvk/USER2-base", trust_remote_code=True)
# embedding_model = SentenceTransformer("ai-forever/FRIDA", trust_remote_code=True)
# embedding_model = SentenceTransformer(
#     "jinaai/jina-embeddings-v3",
#     trust_remote_code=True,
#     model_kwargs={"default_task": "separation"},
# )
# embedding_model = SentenceTransformer(
#     "sergeyzh/BERTA", trust_remote_code=True, default_prompt_name="Clustering"
# )
embedding_model = "all-mpnet-base-v2"


@app.command()
def train(
    save_path: Path = Path("data/models/bertopic"),
    topic_info_save_path: Path = Path("data/topic_info.csv"),
    min_topic_size: int = 30,
    collection_name: str = AUGMENTED_COLLECTION,
):
    save_path.parent.mkdir(exist_ok=True, parents=True)
    collection = mongo_client[RAW_DB_NAME][collection_name]
    dataset = list(doc["text"] for doc in collection.find())

    topic_model = BERTopic(
        # embedding_model="all-mpnet-base-v2",
        embedding_model=embedding_model,
        min_topic_size=min_topic_size,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model["keybert"],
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
def topics(
    load_path: Path,
    topic_info_save_path: Path = Path("data/topic_info.csv"),
    representation_model_name: Literal["ollama", "keybert"] = "keybert",
):
    collection = mongo_client[RAW_DB_NAME][AUGMENTED_COLLECTION]
    dataset = list(doc["text"] for doc in collection.find())
    topic_model = BERTopic.load(load_path)
    topic_model.update_topics(
        dataset,
        representation_model=representation_model[representation_model_name],
    )
    topic_model.get_topic_info().to_csv(topic_info_save_path)


if __name__ == "__main__":
    app()
