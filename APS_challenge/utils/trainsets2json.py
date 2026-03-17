import json
from pathlib import Path


def build_dataset_json(data_root, output_json):

    data_root = Path(data_root)

    # 找到所有类别文件夹
    classes = sorted([d.name for d in data_root.iterdir() if d.is_dir()])

    # 类别 -> label
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    samples = []

    for class_name in classes:

        class_dir = data_root / class_name
        label = class_to_idx[class_name]

        for img_path in class_dir.glob("*.jpg"):

            samples.append({
                "image_path": str(img_path),
                "class_name": class_name,
                "label": label
            })

    print("Total samples:", len(samples))
    print("Total classes:", len(classes))

    with open(output_json, "w") as f:
        json.dump(samples, f, indent=2)

    print("Saved JSON to:", output_json)


if __name__ == "__main__":

    data_root = "APS_challenge/data/train_aug"
    output_json = "APS_challenge/data/train_aug_annotations.json"

    build_dataset_json(data_root, output_json)