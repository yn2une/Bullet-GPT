"""Plot Bullet-GPT training metrics from a CSVLogger file."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_metrics(path):
    steps, train_losses, val_losses, throughputs = [], [], [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        # DictReader 使用第一行的列名作为字典的键 读出的值都是字符串。
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))
            throughputs.append(float(row["tokens_per_sec"]))

    if not steps:
        raise ValueError(f"No training records in {path}")
    return steps, train_losses, val_losses, throughputs


def save_plot(fig, ax, title, ylabel, path):
    # 两张图共用的排版和保存逻辑。
    ax.set_title(title, loc="left", weight="bold", pad=14)
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("assets"))
    args = parser.parse_args()

    steps, train_losses, val_losses, throughputs = load_metrics(args.log)
    args.out.mkdir(parents=True, exist_ok=True)

    # 绘制 Loss 曲线
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(steps, train_losses, label="Train", color="#2563eb", marker=".")
    ax.plot(steps, val_losses, label="Validation", color="#c2410c", marker=".")
    ax.legend(frameon=False)

    save_plot(
        fig,
        ax,
        "Bullet-GPT | Loss",
        "Cross-entropy",
        args.out / "loss_curve.png",
    )

    # 绘制吞吐量曲线
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(steps, throughputs, color="#087f73", marker=".")
    ax.yaxis.set_major_formatter("{x:,.0f}")

    save_plot(
        fig,
        ax,
        "Bullet-GPT | Throughput",
        "Tokens/s",
        args.out / "throughput.png",
    )


if __name__ == "__main__":
    main()
