import torch

from .tokenizer import CharTokenizer


class TextDataset:
    def __init__(self, text: str, tokenizer: CharTokenizer, train_ratio: float = 0.9):
        ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        n = int(train_ratio * len(ids))
        self.train_ids = ids[:n]
        self.val_ids = ids[n:]

    def get_batch(
        self, split: str, batch_size: int, block_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if split not in ("train", "val"):
            raise ValueError(f"Invalid split:{split}")

        data = self.train_ids if split == "train" else self.val_ids
        idx = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[i : i + block_size] for i in idx])
        y = torch.stack([data[i + 1 : i + 1 + block_size] for i in idx])

        return x, y
