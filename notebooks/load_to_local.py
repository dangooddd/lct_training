# %%
from pymongo import MongoClient
from tqdm import tqdm
import pandas as pd


client = MongoClient("localhost", 62301)
try:
    client.admin.command("ping")
    print("Mongo connected")
except Exception as e:
    print(f"Error connecting mongo: {e}")

raw_db = client["raw"]
clean_db = client["clean"]

raw_texts = raw_db["banki.ru"]
clean_texts = clean_db["texts"]
texts_count = clean_texts.count_documents({})

print("Getting raw data...")
raw_data = {}
for data in tqdm(raw_texts.find({}), total=texts_count):
    id = data["id"]
    isCountable = data["isCountable"]
    raw_data[id] = isCountable

print("Getting aggregated clean data")
df_data = {"id": [], "text": [], "isCountable": []}
for text in tqdm(clean_texts.find({}), total=texts_count):
    id = text["id"]
    text = text["text"]
    countable = raw_data[id]
    df_data["id"].append(id)
    df_data["text"].append(text)
    df_data["isCountable"].append(countable)


# %%
import seaborn
import matplotlib.pyplot as plt

df = pd.DataFrame(df_data)
df.set_index("id")
df.head()

# %%
disp_stat = df["isCountable"].fillna("Missing")
seaborn.countplot(disp_stat)
plt.show()

# %%
df.to_csv("../data/cleaned_texts.csv", index=False)
