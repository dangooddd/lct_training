# %%
from nltk.util import ngrams
from typing import Optional
from collections import Counter, defaultdict
import pandas as pd

df = pd.read_csv("../data/cleaned_texts.csv")
texts = list(df["text"])
print(len(texts))
list_texts = list(filter(lambda text: isinstance(text, str), texts))
texts_count = len(list_texts)
print(texts_count)
texts = "\n".join(list_texts)

print("Splitting text...")
tokens = texts.split()

word_freqs = Counter(tokens)
print(f"Initial vocab size: {len(word_freqs)}")
print(f"Top 10 words: {word_freqs.most_common(10)}")
print(
    f"Words with at least 1000 count: {len([word for word in word_freqs if word_freqs[word] > 100])}"
)

# %%
# n = 1: 10_000
# n = 2: 3_000
# n = 3: 1_000
# n = 4: 100
# n = 5: 0
n = 2
n_take = 200
n_top = 10
n_last = 10

print(f"Calculating {n}grams...")
ngram_list = list(ngrams(tokens, n))
print(ngram_list[0])
ngram_counts = Counter(ngram_list)
ngrams_sorted = ngram_counts.most_common()

print(f"Total {n}grams: {len(ngrams_sorted)}")

print(f"\nFirst {n_last} {n}grams:")
for ngram in ngrams_sorted[:n_top]:
    print(ngram)

print(f"\nLast {n_last} {n}grams:")
for ngram in ngrams_sorted[n_take - n_last : n_take]:
    print(ngram)

# %%
from lct_training.tokenization import n_grams

tokenized_texts = [text.split() for text in list_texts]
dictionary = n_grams.Dictionary(tokenized_texts)

# %%
rand_text = tokenized_texts[100]
print(dictionary.decode(dictionary.doc2bow(rand_text)))

# %%
