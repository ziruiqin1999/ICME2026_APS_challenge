import random
import shutil
from pathlib import Path

from PIL import Image, ImageFilter
from torchvision import transforms


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_file(path):
    return path.suffix.lower() in IMG_EXTS


class RandomGaussianBlur:
    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            radius = random.uniform(0.3, 1.0)
            img = img.filter(ImageFilter.GaussianBlur(radius))
        return img


def build_aug_transform(size=512):
    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=size,
            scale=(0.75, 1.0),
            ratio=(0.85, 1.15),
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.RandomRotation(15)
        ], p=0.7),
        transforms.RandomApply([
            transforms.RandomAffine(
                degrees=0,
                translate=(0.06, 0.06),
                scale=(0.92, 1.08),
                shear=8,
            )
        ], p=0.5),
        transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.18,
                contrast=0.18,
                saturation=0.12,
                hue=0.03,
            )
        ], p=0.8),
        RandomGaussianBlur(p=0.2),
    ])


def copy_dataset(src, dst):
    if dst.exists():
        raise RuntimeError(f"{dst} already exists")
    shutil.copytree(src, dst)


def augment_class(class_dir, target_count, transform):

    imgs = [p for p in class_dir.iterdir() if is_image_file(p)]
    n = len(imgs)

    if n >= target_count:
        return

    need = target_count - n

    for i in range(need):

        src = random.choice(imgs)

        with Image.open(src) as img:
            img = img.convert("RGB")
            aug = transform(img)

        name = f"{src.stem}_aug_{i:04d}.jpg"
        aug.save(class_dir / name, quality=95)


def main():

    src_root = Path("APS_challenge/data/train")
    dst_root = Path("APS_challenge/data/train_aug")

    minority_threshold = 100
    target_count = 180

    transform = build_aug_transform(512)

    copy_dataset(src_root, dst_root)

    for class_dir in sorted(dst_root.iterdir()):

        if not class_dir.is_dir():
            continue

        imgs = [p for p in class_dir.iterdir() if is_image_file(p)]
        count = len(imgs)

        print(f"{class_dir.name}: {count}")

        if count < minority_threshold:
            augment_class(class_dir, target_count, transform)

            new_count = len([p for p in class_dir.iterdir() if is_image_file(p)])

            print(f" -> augmented to {new_count}")


if __name__ == "__main__":
    main()