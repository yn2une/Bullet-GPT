class CharTokenizer:
    def __init__(self, text=None, *, vocab=None):
        if vocab is None:
            self.vocab = sorted(set(text))
        else:
            self.vocab = list(vocab)

        self.vocab_size = len(self.vocab)
        # char级别的tokenizer初始化的时候就是找一个text作为素材
        # 然后建立一个词表
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        # enumerate的语法是返回一个迭代器 每次吐出一个（索引，值）对
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @classmethod
    def from_vocab(cls, vocab):
        return cls(vocab=vocab)

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)
