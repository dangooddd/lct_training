from nltk.util import ngrams
from collections import Counter, defaultdict


class Dictionary:
    def __init__(
        self,
        docs: list[list[str]],
        n_grams=3,
        vocab_sizes=[5000, 3000, 1000],
    ):
        self.i2t = {}
        self.ngrams = {}
        self.total_ngrams = n_grams

        combined_tokens = self._init_dict(docs)
        for i in range(2, n_grams + 1):
            self._init_ngram(i, combined_tokens)

    def _init_dict(self, docs: list[list[str]]) -> list[int]:
        combined = []
        for word in [word for text in docs for word in text.split()]:
            combined.append(self.add_token(word))
        return combined

    def _init_ngram(self, ngram: int, combined_tokens: list[int]):
        self.ngrams[ngram] = Counter(ngram(combined_tokens, ngram))

    def __getitem__(self, idx: int) -> str:
        return self.i2t[idx]

    def add_token(self, token: str) -> int:
        if token in self.t2i.keys():
            return
        id = len(self.t2i)
        self.t2i[token] = id
        self.i2t[id] = token
        return id

    def word_tokenize(self, doc: str) -> list[int]:
        tokens = [self.t2i.get(word, -1) for word in doc.split()]
        return tokens

    def doc2bow(self, doc: str) -> list[tuple[int, int]]:
        tokens = self.word_tokenize(doc)
        for i in range(len(self.ngrams) - 1, -1, -1):
            tokens = self._subs(tokens, i)

    def _subs(self, tokens: list[int], ngram_idx: int) -> list[int]:
        pass


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/cleaned_texts.csv")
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

    print("Calculating bigrams...")
    bigram_list = list(ngrams(tokens, 2))
    bigram_counts = Counter(bigram_list)
    bigrams_sorted = bigram_counts.most_common()

    print(f"Total bigrams: {len(bigrams_sorted)}")
    bigram_threshold = 100
    print(f"Bigrams with at least {bigram_threshold} count: ", end="")
    print(len(list(filter(lambda c: c[1] > bigram_threshold, bigrams_sorted))))

    low_n = 10
    for bigram in bigrams_sorted[::-1]:
        if bigram[1] > 100:
            print(" ".join(bigram[0]), ":", bigram[1])
            low_n -= 1
        if low_n <= 0:
            break
