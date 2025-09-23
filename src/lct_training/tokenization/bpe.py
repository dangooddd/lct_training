from collections import defaultdict

class Dictionary:
    def __init__(self):
        self.token2id = {}
        self.id2token = {}

    def add_token(self, token):
        id = len(self.token2id)
        self.token2id[token] = id
        self.id2token[id] = token


def word_tokens(texts: list[list[str]]):
    combined_text = sum(init_tokens)
    for token in tqdm(combined_text, desc="Building Initial Vocab"):
        pass


def bpe_tokenize(init_tokens: list[list[str]], target_vocab_size=5000):
    initial_vocab = defaultdict(int)

if __name__ == "__main__":
    import
