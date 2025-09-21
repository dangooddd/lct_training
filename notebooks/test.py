# %%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch

# Load the CSV file
data = pd.read_csv("../data/lct-55.csv", index_col=0)
data[["text"]].head()

# %%
# Print a random text from the dataset
random_index = np.random.randint(0, len(data))
random_text = data.iloc[random_index]["text"]
print(f"Random text (index {random_index}):")
print("-" * 50)
print(random_text)
print("-" * 50)

# %%
# Load ALBERT model and tokenizer
model_name = "albert-base-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# %%
# Get embedding for the random text
def get_albert_embedding(text):
    # Tokenize the text
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)

    # Get model outputs
    with torch.no_grad():
        outputs = model(**inputs)

    # Use the [CLS] token embedding as the sentence representation
    embedding = outputs.last_hidden_state[:, 0, :].numpy()
    return embedding

# Get embedding
embedding = get_albert_embedding(random_text)
print(f"Embedding shape: {embedding.shape}")

# %%
