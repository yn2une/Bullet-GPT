from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 16
    n_embd: int = 32
    n_head: int = 4
    n_layer: int = 4

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_head

    def __post_init__(self) -> None:
        if self.n_head <= 0 or self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by a positive n_head")


@dataclass
class TrainConfig:
    batch_size: int = 256
    learning_rate: float = 3e-4
    max_iters: int = 10000
    eval_interval: int = 100
    eval_iters: int = 20
    save_interval: int = 200
