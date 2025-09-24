from nltk.util import ngrams
from collections import Counter, defaultdict
import logging

logger = logging.getLogger(__name__)


class Dictionary:
    def __init__(
        self,
        docs: list[list[str]],
        vocab_sizes=[10_000, 3_000, 1_000, 100],
    ):
        self.i2t = {}
        self.ngrams = defaultdict(dict)
        self.total_ngrams = len(vocab_sizes)

        for i in range(len(vocab_sizes)):
            self._init_ngram(i + 1, docs, vocab_sizes[i])

    def _init_ngram(self, n: int, docs: list[list[str]], target_size: int) -> None:
        logger.info(f"Initializing {n} grams...")

        text_ngrams = [list(ngrams(text, n)) for text in docs]

        ngrams_sets = [set(ng) for ng in text_ngrams]
        df = defaultdict(int)
        for text in ngrams_sets:
            for ngram in text:
                df[ngram] += 1

        all_ngrams = [ng for text_ng in text_ngrams for ng in text_ng]
        logger.info(f"All ngrams size: {len(all_ngrams)}")
        ngram_counter = Counter(all_ngrams)
        most_common = [(val / df[key], key) for key, val in ngram_counter.items()]
        most_common.sort(reverse=True)

        for _, token in most_common[:target_size]:
            self.add_ngram_token(n, token)

    def __getitem__(self, idx: int) -> str:
        return self.i2t[idx]

    def add_ngram_token(self, n: int, token: str | tuple[str]) -> None:
        if isinstance(token, str):
            text = token
        else:
            text = " ".join(token)
        id = len(self.i2t)
        self.i2t[id] = text
        self.ngrams[n][token] = id

    def doc2bow(self, doc: list[str]) -> list[tuple[int, int]]:
        tokens = []
        for n in reversed(range(1, self.total_ngrams + 1)):
            it = 0
            newdoc = []
            while it < len(doc) - n + 1:
                seq = tuple(doc[it : it + n])
                if seq in self.ngrams[n]:
                    tokens.append(self.ngrams[n][seq])
                    it += n
                else:
                    newdoc.append(doc[it])
                    it += 1
            doc = newdoc
        counts = Counter(tokens)
        ret = [(key, val) for key, val in counts.items()]
        return ret

    def decode(self, bow: list[tuple[int, int]]):
        words = []
        for token, _ in bow:
            words.append(self[token])
        return ", ".join(words)

    def __len__(self):
        return len(self.i2t)
