import argparse
import time

import torch

from bullet_gpt.checkpoint import resume_training, save_checkpoint
from bullet_gpt.config import GPTConfig, TrainConfig
from bullet_gpt.data import TextDataset
from bullet_gpt.logger import CSVLogger
from bullet_gpt.model import BulletGPT
from bullet_gpt.tokenizer import CharTokenizer


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max_iters", type=int, default=None)

    return parser.parse_args()


@torch.no_grad()
def estimate_loss(
    model: BulletGPT,
    dataset: TextDataset,
    device: torch.device,
    train_config: TrainConfig,
):
    # 这个函数的职责就是从训练集和验证集里各自抽取若干个batch计算loss返回结果
    result = {}
    was_training = model.training
    model.eval()

    for split in ("train", "val"):
        losses = []
        for _ in range(train_config.eval_iters):
            x, y = dataset.get_batch(
                split, train_config.batch_size, model.config.block_size
            )
            x = x.to(device)
            y = y.to(device)
            _, loss = model(x, y)
            # 强调一下 cross_entropy返回的是对这一个batch所有位置所有样本求平均的结果
            # 即loss是一个标量
            losses.append(loss)
        result[split] = torch.stack(losses).mean().item()
    model.train(was_training)
    return result


def main():
    torch.manual_seed(42)

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    if args.resume is not None:
        model, tokenizer, optimizer, start_step, train_config = resume_training(
            path=args.resume, device=device
        )

    else:
        tokenizer = CharTokenizer(text)
        model_config = GPTConfig(vocab_size=tokenizer.vocab_size)
        train_config = TrainConfig()

        model = BulletGPT(model_config).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate)

        start_step = 0

    num_params = sum(p.numel() for p in model.parameters())
    dataset = TextDataset(text, tokenizer)

    print(f"Model parameters:{num_params:,}")
    if args.max_iters is not None:
        train_config.max_iters = args.max_iters
    if train_config.max_iters <= start_step:
        raise ValueError(
            f"max_iters ({train_config.max_iters}) must be greater "
            f"than start_step ({start_step})"
        )
    logger = CSVLogger(
        path="logs/baseline.csv",
        resume_step=start_step if args.resume is not None else None,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    interval_start = time.perf_counter()
    # 表示当前统计区间的开始时间
    interval_tokens = 0
    # 当前统计区间内处理的token总数

    for step in range(start_step, train_config.max_iters):
        x, y = dataset.get_batch(
            "train", train_config.batch_size, model.config.block_size
        )
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        interval_tokens += x.numel()

        if (step + 1) % train_config.eval_interval == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            elapsed = time.perf_counter() - interval_start
            tokens_per_sec = interval_tokens / elapsed
            losses = estimate_loss(model, dataset, device, train_config)
            print(
                f"step{step + 1} | "
                f"train loss {losses['train']:.4f}| "
                f"val loss {losses['val']:.4f} | "
                f"{tokens_per_sec:8.2f} tokens/s"
            )
            logger.log(
                step=step + 1,
                train_loss=losses["train"],
                val_loss=losses["val"],
                tokens_per_sec=tokens_per_sec,
            )
        if (
            step + 1
        ) % train_config.save_interval == 0 or step + 1 == train_config.max_iters:
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                tokenizer=tokenizer,
                step=step + 1,
                path="checkpoints/latest.pt",
                train_config=train_config,
            )
        if (step + 1) % train_config.eval_interval == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            interval_start = time.perf_counter()
            interval_tokens = 0
    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device)
        print(f"Peak GPU Memory: {peak_memory / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
