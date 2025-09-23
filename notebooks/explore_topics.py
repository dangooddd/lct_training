# %%
from pymongo import MongoClient

client = MongoClient("localhost", 62301)
try:
    client.admin.command("ping")
    print("Mongo connected")
except Exception as e:
    print(f"Error: {e}")

# %%
clean_db = client["clean"]
text_collection = clean_db["texts"]
text_count = text_collection.count_documents({})
print(text_count)

# %%
empty_docs = text_collection.count_documents({"text": ""})
print(empty_docs)
# %%
random_sample = text_collection.find_one({})
print("Random sample:")
print(" ".join(random_sample["text"].split()[:7]), "...")
print(" ".join(random_sample["text"].split()[10:15]), "...")


# %%
import gensim
import logging
from gensim import corpora
from gensim.models import LdaMulticore

logging.basicConfig(level=logging.INFO)

texts = [list(text["text"].split()) for text in text_collection.find({})]
texts = [list(filter(lambda word: word != "банк", text)) for text in texts]
print(f"Corpora size: {len(texts)}")

# %%
dictionary = corpora.Dictionary(texts)
corpus = [dictionary.doc2bow(text) for text in texts]

# %%
lda = LdaMulticore(
    corpus=corpus,
    id2word=dictionary,
    num_topics=20,
    random_state=42,
    passes=20,
    iterations=400,
    workers=10,
    alpha=0.001,
    eta=0.001,
)

# %%
for idx, topic in lda.print_topics(num_words=5):
    print(topic)


# %%
from gensim.models import HdpModel
from gensim import corpora
from tqdm import tqdm
import pandas as pd
import logging

logger = logging.getLogger()


def ngram_tokenize(texts) -> list[list[str]]:
    tokenized = []
    for text in tqdm(texts):
        try:
            tokenized.append(text.split())
        except Exception as e:
            logger.warning(f"Exception occured: {e}")
    return tokenized


def train_hdp(tokenized_texts) -> HdpModel:
    dictionary = corpora.Dictionary(tokenized_texts)

    corpus = [dictionary.doc2bow(doc) for doc in tokenized_texts]
    print(dictionary.doc2bow(tokenized_texts[10]))
    print(len(tokenized_texts[10]))
    print(len(dictionary))
    # hdp = HdpModel(corpus, dictionary)
    return None  # hdp


df = pd.read_csv("../data/cleaned_texts.csv")
print(df.head())
texts = ngram_tokenize(list(df["text"]))
print(len(texts))
print("Training hdp...")
hdp = train_hdp(texts)

# %%
topics = hdp.print_topics(num_topics=5, num_words=10)
for topic in topics:
    print(topic)
# %%
