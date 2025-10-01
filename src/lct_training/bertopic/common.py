from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
from bertopic.representation import OpenAI, KeyBERTInspired
from sentence_transformers import SentenceTransformer
from typing import Literal
from ..util import readlines_protected
from ..config import STOPWORDS_DICTIONARY_PATH
import openai
import nltk
import re


def vectorizer_model(n_gram_range: tuple[int, int] = (1, 2)):
    nltk.download("stopwords")
    russian_stopwords = stopwords.words("russian")
    english_stopwords = stopwords.words("english")
    custom_stopwords = readlines_protected(STOPWORDS_DICTIONARY_PATH)

    return CountVectorizer(
        ngram_range=(1, 2),
        stop_words=russian_stopwords + english_stopwords + custom_stopwords,
        max_df=0.9,
        preprocessor=lambda x: re.sub(r"\d+", "", x),
    )


def representation_model_ollama(model: str = "gemma3:12b"):
    openai_client = openai.OpenAI(
        base_url="http://localhost:11434/v1", api_key="ollama"
    )
    return OpenAI(openai_client, model="gemma3:12b")


def representation_model_keybert(top_n_words: int = 10):
    return KeyBERTInspired(top_n_words=top_n_words)


def embedding_model_jina(task: str = "separation"):
    return SentenceTransformer(
        "jinaai/jina-embeddings-v3",
        trust_remote_code=True,
        model_kwargs={"default_task": task},
        default_prompt_name=task,
    )


def embedding_model_berta(prompt_name: str = "Clustering"):
    return SentenceTransformer(
        "sergeyzh/BERTA", trust_remote_code=True, default_prompt_name="Clustering"
    )


representation_model = {
    "keybert": representation_model_keybert,
    "ollama": representation_model_ollama,
}

embedding_model = {
    "berta": embedding_model_berta,
    "jina": embedding_model_jina,
    "default": lambda: "all-mpnet-base-v2",
}

Embedding = Literal["berta", "jina", "default"]
Representation = Literal["ollama", "keybert"]


# ollama = representation_model["ollama"]()
# print(ollama.default_prompt_)
# print("---------------------")
# print(ollama.default_system_prompt_)
