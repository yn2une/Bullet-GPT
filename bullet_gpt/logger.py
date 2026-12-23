import csv
from pathlib import Path


class CSVLogger:
    def __init__(self, path, resume: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if not resume or not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "train_loss", "val_loss", "tokens_per_sec"])

    def log(self, step, train_loss, val_loss, tokens_per_sec):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([step, train_loss, val_loss, tokens_per_sec])
