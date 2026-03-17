import csv

def read_pred_file(path):
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_id, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            if "," in line:
                parts = [x.strip() for x in line.split(",", 1)]
            else:
                parts = line.split()

            if len(parts) != 2:
                raise ValueError(f"{path} 第 {line_id} 行格式错误: {line}")

            name, label = parts

            if name in data:
                raise ValueError(f"{path} 中出现重复图片名: {name}")

            data[name] = int(label)

    return data


def merge_predictions(file1, file2, file3, out_file):
    p1 = read_pred_file(file1)
    p2 = read_pred_file(file2)
    p3 = read_pred_file(file3)

    s1, s2, s3 = set(p1.keys()), set(p2.keys()), set(p3.keys())

    if not (s1 == s2 == s3):
        raise ValueError(
            f"三个文件图片名不一致:\n"
            f"file1={len(s1)}, file2={len(s2)}, file3={len(s3)}"
        )

    names = sorted(s1)

    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "pred1", "pred2", "pred3"])

        for n in names:
            writer.writerow([n, p1[n], p2[n], p3[n]])

    print(f"Merged {len(names)} samples -> {out_file}")


if __name__ == "__main__":
    merge_predictions(
        "APS_challenge/test_outputs/submission.txt",
        "APS_challenge/test_outputs/submission2.txt",
        "APS_challenge/test_outputs/submission3.txt",
        "APS_challenge/test_outputs/merged_predictions.csv"
    )