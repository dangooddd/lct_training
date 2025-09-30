from pathlib import Path

RAW_DB_NAME = "raw"
CLEAN_DB_NAME = "clean"
MONGO_PORT = 62301
MONGO_HOST = "localhost"
BEFORE_AUGMENTATION_COLLECTION = "before_augmentation"
AUGMENTED_COLLECTION = "augmented"
STOPWORDS_DICTIONARY_PATH = Path("config/custom_stopwords.txt")
ZEROSHOT_DICTIONARY_PATH = Path("config/zeroshot_topics.txt")
