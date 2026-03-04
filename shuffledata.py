import os
import random
import shutil

source_dir = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/fruits_and_vegetables"  # исходные папки с классами
dest_dir = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/data"  # новая структура train/val/test

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# Создаём папки для train, val, test
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(dest_dir, split), exist_ok=True)

for category in os.listdir(source_dir):
    category_path = os.path.join(source_dir, category)
    if not os.path.isdir(category_path):
        continue

    images = os.listdir(category_path)
    random.shuffle(images)  # перемешиваем

    n_total = len(images)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_imgs = images[:n_train]
    val_imgs = images[n_train:n_train+n_val]
    test_imgs = images[n_train+n_val:]

    for split, split_imgs in zip(["train", "val", "test"], [train_imgs, val_imgs, test_imgs]):
        split_category_path = os.path.join(dest_dir, split, category)
        os.makedirs(split_category_path, exist_ok=True)

        for idx, img in enumerate(split_imgs, start=1):
            ext = os.path.splitext(img)[1]  # сохраняем расширение jpg/png
            new_name = f"img{idx}{ext}"
            shutil.copy(os.path.join(category_path, img),
                        os.path.join(split_category_path, new_name))

print("Dataset разделён и файлы пронумерованы!")