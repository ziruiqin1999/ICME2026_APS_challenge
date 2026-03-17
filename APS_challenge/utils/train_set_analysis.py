import os
import json
from pathlib import Path

def count_images_in_folders(root_dir):
    root = Path(root_dir)

    result = {}

    for class_dir in root.iterdir():
        if class_dir.is_dir():
            count = 0

            for file in class_dir.iterdir():
                if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                    count += 1

            result[class_dir.name] = count

    return result


if __name__ == "__main__":
    train_dir = "APS_challenge/data/train"   # 修改成你的路径

    stats = count_images_in_folders(train_dir)

    print(stats)

    # 保存成 json
    with open("train_class_count.json", "w") as f:
        json.dump(stats, f, indent=4)