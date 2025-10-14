from pathlib import Path

RAW_DB_NAME = "raw"
CLEAN_DB_NAME = "clean"
MONGO_PORT = 62301
MONGO_HOST = "localhost"
BEFORE_AUGMENTATION_COLLECTION = "before_augmentation"
AUGMENTED_COLLECTION = "augmented_split"
AUGMENTED_TOPIC_COLLECTION = "augmented_topic"
CLASSIFICATION_COLLECTION = "classification"
STOPWORDS_DICTIONARY_PATH = Path("config/custom_stopwords.txt")
ZEROSHOT_DICTIONARY_PATH = Path("config/zeroshot_topics.txt")
DEFAULT_TOPIC_MODEL_PATH = "data/models/bertopic"
DEFAULT_SENTIMENT_MODEL_PATH = "data/models/sentiment"
DEFAULT_SENTIMENT_MODEL_NAME = "cointegrated/rubert-tiny-sentiment-balanced"
SENTIMENT_TO_NUM = {
    "neutral": 0,
    "negative": 1,
    "positive": 2,
    "skip": 3,
}
