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
        offset = torch.arange(block_size)

        indices = idx.unsqueeze(1) + offset

        x = data[indices]
        y = data[indices + 1]
        # 这里做了一个优化 之前为了方便理解用的for循环 每一轮引用get_batch的时候
        # 都要重新做一次切片 取样 现在直接利用广播机制 相当于把cpu的循环操作交给
        # 底层张量算子批量完成

        return x, y
