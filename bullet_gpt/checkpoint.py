from dataclasses import asdict
from pathlib import Path

import torch

from .config import GPTConfig, TrainConfig
from .model import BulletGPT
from .tokenizer import CharTokenizer


def save_checkpoint(model, optimizer, tokenizer, step, path, train_config: TrainConfig):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": asdict(model.config),
        "train_config": asdict(train_config),
        "vocab": tokenizer.vocab,
        "step": step,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    torch.save(checkpoint, path)


def _load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    # 这里是先把数据搬到cpu上 保证兼容性 后续训推是会在cuda上的

    model_config = GPTConfig(**checkpoint["model_config"])
    model = BulletGPT(model_config)
    model.load_state_dict(checkpoint["model"])

    model = model.to(device)
    tokenizer = CharTokenizer.from_vocab(checkpoint["vocab"])

    return model, tokenizer, checkpoint


def load_checkpoint(path, device):
    model, tokenizer, _ = _load_checkpoint(path, device)
    model.eval()
    return model, tokenizer


def resume_training(path, device):
    model, tokenizer, checkpoint = _load_checkpoint(path, device)
    train_config = TrainConfig(**checkpoint["train_config"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate)
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_step = checkpoint["step"]
    torch.set_rng_state(checkpoint["rng_state"])
    if torch.cuda.is_available() and checkpoint["cuda_rng_state"] is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

    model.train()
    return model, tokenizer, optimizer, start_step, train_config
