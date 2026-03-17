import json
from pathlib import Path


def build_test_json(data_root, output_json):

    data_root = Path(data_root)

    samples = []

    for img_path in data_root.glob("*"):

        if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:

            samples.append({
                "image_path": str(img_path),
                "class_name": None,
                "label": None
            })

    print("Total test images:", len(samples))

    with open(output_json, "w") as f:
        json.dump(samples, f, indent=2)

    print("Saved JSON to:", output_json)


if __name__ == "__main__":

    data_root = "APS_challenge/data/val_noclass"
    output_json = "APS_challenge/data/val_annotations.json"

    build_test_json(data_root, output_json)