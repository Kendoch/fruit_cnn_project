import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch.nn as nn
import numpy as np
import time
import os
import json

device = torch.device("cpu")

# ================= DATA =================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

test_path = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/data/test"
model_path = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/models"
price_json = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/prices.json"

test_dataset = datasets.ImageFolder(test_path, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=16)
class_names = test_dataset.classes
class_names = [c.strip() for c in test_dataset.classes]
num_classes = len(class_names)

with open(price_json) as f:
    price_dict = json.load(f)

# ================= METRICS =================

def top5_accuracy(outputs, labels):
    top5 = torch.topk(outputs, 5, dim=1).indices
    correct = 0
    for i in range(labels.size(0)):
        if labels[i] in top5[i]:
            correct += 1
    return correct


def evaluate(model, name):

    print(f"\n========== Evaluating {name} ==========")

    model.load_state_dict(
        torch.load(f"{model_path}/{name}.pth", map_location=device)
    )

    model.eval()

    all_preds = []
    all_labels = []
    top1_correct = 0
    top5_correct = 0

    real_prices = []
    predicted_prices = []

    start_time = time.time()

    with torch.no_grad():
        for images, labels in test_loader:

            outputs = model(images)


            _, preds = torch.max(outputs, 1)

            top1_correct += (preds == labels).sum().item()
            top5_correct += top5_accuracy(outputs, labels)

            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

            for i in range(len(preds)):
                true_class = class_names[labels[i]]
                pred_class = class_names[preds[i]]

                real_prices.append(price_dict[true_class.strip()])
                predicted_prices.append(price_dict[pred_class.strip()])

    end_time = time.time()

    # ===== METRICS =====
    top1 = top1_correct / len(test_dataset)
    top5 = top5_correct / len(test_dataset)

    mae = mean_absolute_error(real_prices, predicted_prices)
    rmse = np.sqrt(mean_squared_error(real_prices, predicted_prices))

    model_size = os.path.getsize(f"{model_path}/{name}.pth") / 1e6
    inference_time = (end_time - start_time) / len(test_dataset)

    print(f"Top-1 Accuracy: {top1:.4f}")
    print(f"Top-5 Accuracy: {top5:.4f}")
    print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}")

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    return {
        "top1_accuracy": top1,
        "top5_accuracy": top5,
        "mae": mae,
        "rmse": rmse,
        "inference_time": inference_time,
        "model_size_mb": model_size,
        "report": classification_report(all_labels, all_preds, output_dict=True),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist()
    }
# ================= MODELS =================

model_dict = {
    "resnet50": models.resnet50(),
    "alexnet": models.alexnet(),
    "vgg16": models.vgg16(),
    "googlenet": models.googlenet(aux_logits=False),
    "efficientnet": models.efficientnet_b0()
}


results = {}

for name, model in model_dict.items():

    if name == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "alexnet":
        model.classifier[6] = nn.Linear(4096, num_classes)

    elif name == "vgg16":
        model.classifier[6] = nn.Linear(4096, num_classes)

    elif name == "googlenet":
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "efficientnet":
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    results[name] = evaluate(model, name)


with open("/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/evaluation_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nAll results saved to evaluation_results.json")