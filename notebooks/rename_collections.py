# %%
from pymongo import MongoClient

client = MongoClient("localhost", 62301)
try:
    client.admin.command("ping")
    print("Connected to MongoDB server")
except Exception:
    print("Server not available")
# %%
RENAME = "after_llm"
NAME = "ollama_augmented"

# %%
collection = client["raw"][RENAME]
collection.rename(NAME)

# %%
client["raw"].list_collection_names()
