import pandas as pd
import argparse
import tqdm
import torch
from transformers import AutoTokenizer, AutoModel


class AlbertEmbeddingExtractor:

    def __init__(self, model_name):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

    def get_embedding(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)

        with torch.no_grad():
            outputs = self.model(**inputs)

        embedding = outputs.last_hidden_state[:, 0, :].numpy()
        return embedding

if __name__ == "__main__":
    data = pd.read_csv("data/lct-55.csv", index_col=0)
    model_name = "albert-base-v2"
    extractor = AlbertEmbeddingExtractor(model_name)

    # get batch_size from argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    # get batch_size from argparse
    batch_size = args.batch_size

    # get embeddings in batches
    embeddings = []

    try:
        for i in tqdm.tqdm(range(0, len(data), batch_size)):
            batch_text = data["text"].iloc[i:i+batch_size].tolist()
            batch_embeddings = extractor.get_embedding(batch_text)
            embeddings.extend(batch_embeddings)

        data["embedding"] = embeddings
    except KeyboardInterrupt:
        print("Interrupted by user")
        exit(1)
    except Exception as e:
        print(f"An error occurred: {e}")

    data.to_csv("data/lct-55-embeddings.csv")
