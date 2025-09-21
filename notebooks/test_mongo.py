# %%
from pymongo import MongoClient

client = MongoClient("localhost", 62301)
try:
    client.admin.command("ping")
    print("Connected to MongoDB server")
except:
    print("Server not available")

# %%
testdb = client["testdb"]
testcol = testdb["testcol"]

# %%
testcol.insert_one({
    "name": "Dima",
    "profession": "pidor",
})
# %%

for doc in testcol.find():
    print(doc)
