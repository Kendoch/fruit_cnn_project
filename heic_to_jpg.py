from pillow_heif import register_heif_opener
from PIL import Image
import os

# Регистрируем HEIC-поддержку в Pillow
register_heif_opener()

# Путь к папке с данными
data_path = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/data"

# Обработка train, val, test
for dataset in ["train", "val", "test"]:
    dataset_path = os.path.join(data_path, dataset)
    if not os.path.exists(dataset_path):
        print(f"[Skipped] {dataset_path} не существует")
        continue

    print(f"\n[Processing] {dataset_path}")

    # Проходим по всем классам
    for class_name in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_name)
        if os.path.isdir(class_path):
            for fname in os.listdir(class_path):
                if fname.lower().endswith(".heic"):
                    heic_path = os.path.join(class_path, fname)
                    image = Image.open(heic_path)
                    jpg_path = os.path.splitext(heic_path)[0] + ".jpg"
                    image.save(jpg_path, "JPEG")
                    print(f"[Converted] {fname} -> {os.path.basename(jpg_path)}")

print("\nВсе .heic файлы конвертированы ✅")