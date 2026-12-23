import csv
from pathlib import Path


# 这一部分由ChatGPT独立完成 函数已经封装好 只需要提供path 和 resume_step即可
class CSVLogger:
    HEADER = ["step", "train_loss", "val_loss", "tokens_per_sec"]

    def __init__(self, path, resume_step: int | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if (
            resume_step is None
            or not self.path.exists()
            or self.path.stat().st_size == 0
        ):
            self._initialize()
        else:
            self._truncate_after(resume_step)

    def _initialize(self):
        """Create a new CSV file with a header."""
        with self.path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.HEADER)

    def _truncate_after(self, step: int):
        """Remove records beyond the restored checkpoint step."""
        with self.path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = [row for row in reader if int(row[0]) <= step]

        temp_path = self.path.with_suffix(".csv.tmp")

        with temp_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

        temp_path.replace(self.path)

    def log(
        self,
        step: int,
        train_loss: float,
        val_loss: float,
        tokens_per_sec: float,
    ):
        """Append training metrics to the CSV file."""
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([step, train_loss, val_loss, tokens_per_sec])
