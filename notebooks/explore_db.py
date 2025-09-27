# %%
from pymongo import MongoClient

client = MongoClient("localhost", 62301)
try:
    client.admin.command("ping")
    print("Connected to MongoDB server")
except Exception:
    print("Server not available")

# %%
testdb = client["testdb"]
testcol = testdb["testcol"]
db = client["raw"]
collection = db["after_llm"]
j = 0
for i, doc in enumerate(collection.find()):
    if len(doc["text"]) < 500:
        collection.delete_one({"id": doc["id"]})
    j = i
j


# %%
testcol.insert_one(
    {
        "name": "Dima",
        "profession": "pidor",
    }
)
# %%

for doc in testcol.find():
    print(doc)
# %%

raw_db = client["raw"]
banki = raw_db["banki.ru"]
sravni = raw_db["sravni.ru"]

# %%
banki_len = banki.count_documents({})
sravni_len = sravni.count_documents({})
print(f"Documents in banki.ru: {banki_len}")
print(f"Documents in sravni.ru: {sravni_len}")

# %%
example_banki = banki.find_one({})
print("Keys in banki.ru")
print("\n".join(str(key) for key in example_banki.keys()))

print(f"is countable possible values: {banki.distinct('isCountable')}")
print(f"is countable: {example_banki.get('isCountable')}")
print(f"id: {example_banki.get('id')}")

# %%
import matplotlib.pyplot as plt

pipeline = [{"$group": {"_id": "$isCountable", "count": {"$sum": 1}}}]
counts = {str(doc["_id"]): int(doc["count"]) for doc in banki.aggregate(pipeline)}

plt.bar(list(counts.keys()), list(counts.values()))
plt.show()

# %%

threshold_date = "2024-01-01 00:00:00"
after_date_filter = {"dateCreate": {"$gt": threshold_date}}
after_date = banki.count_documents(after_date_filter)
print(f"Reviews after {threshold_date}: {after_date}/{banki_len}")
# %%

pipeline = [
    {"$match": after_date_filter},
    {"$group": {"_id": "$isCountable", "count": {"$sum": 1}}},
]
counts = {str(doc["_id"]): int(doc["count"]) for doc in banki.aggregate(pipeline)}

plt.bar(list(counts.keys()), list(counts.values()))
plt.show()


# %%
docs = banki.find(after_date_filter)
texts = [doc.get("text") for doc in docs]
print(len(texts))

# %%
import emoji
from tqdm import tqdm

emoji_count = 0
print(f"Total docs: {banki.count_documents(after_date_filter)}")
for doc in tqdm(banki.find(after_date_filter)):
    text = doc.get("text")
    if not text:
        continue
    emoji_count += emoji.emoji_count(text)

print(f"\nEmoji count: {emoji_count}")

# %%
