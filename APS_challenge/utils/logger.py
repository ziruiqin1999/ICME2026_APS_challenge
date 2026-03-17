from pathlib import Path
from datetime import datetime


def build_logger(save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = save_dir / "train.log"

    def logger(msg):
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        full_msg = f"[{time_str}] {msg}"
        print(full_msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(full_msg + "\n")

    return logger