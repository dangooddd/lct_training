# %%
import seaborn as sns
from pymongo import MongoClient
from tqdm import tqdm

client = MongoClient("localhost", 62301)
COLLECTION = "augmented"
INCORRECTLY = "incorrectly_augmented"

counts = []
incorrect_docs = []
for doc in tqdm(client["raw"][COLLECTION].find()):
    counts.append(doc["text"].count("\n"))
    if doc["text"].count("\n") > 30:
        incorrect_docs.append(
            client["raw"]["before_augmentation"].find_one(
                {"id": doc["id"], "service": doc["service"]}
            )
        )

print(len(incorrect_docs))


# %%
import pandas as pd

df = pd.DataFrame({"counts": counts})
print(df)
df.max()

# %%
sns.histplot(data=df, discrete=False, log_scale=(True, False))

# %%
(df["counts"] > 50).sum()
incorrect_docs[0]

# %%
collection = client["raw"][INCORRECTLY]
collection.insert_many(incorrect_docs)

# %%
len(list(collection.find()))

# %%
for doc in tqdm(incorrect_docs):
    id = doc["id"]
    service = doc["service"]
    objects = list(client["raw"]["augmented"].find({"id": id, "service": service}))
    sorted_objects = sorted(objects, key=lambda obj: obj["text"].count("\n"))
    for obj in sorted_objects[1:]:
        client["raw"]["augmented"].delete_one(obj)
