import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder(
    "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/data/train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/data/val",
    transform=val_transform
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

num_classes = len(train_dataset.classes)

os.makedirs("/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/models", exist_ok=True)


def train_model(model, name):
    print(f"\n========== Training {name} ==========")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    for epoch in range(10):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)


            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"{name} Epoch {epoch+1}/10 Loss: {total_loss:.4f}")

    torch.save(
        model.state_dict(),
        f"/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/models/{name}.pth"
    )

    print(f"{name} saved successfully!")


# ===============================
# 🔥 ВСЕ 5 МОДЕЛЕЙ
# ===============================

# # 1️⃣ ResNet50
# resnet = models.resnet50(weights="IMAGENET1K_V1")
# resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)
# train_model(resnet, "resnet50")


# 2️⃣ AlexNet
# alexnet = models.alexnet(weights="IMAGENET1K_V1")
# alexnet.classifier[6] = nn.Linear(4096, num_classes)
# train_model(alexnet, "alexnet")


# # 3️⃣ VGG16
# vgg = models.vgg16(weights="IMAGENET1K_V1")
# vgg.classifier[6] = nn.Linear(4096, num_classes)
# train_model(vgg, "vgg16")


# 4️⃣ GoogLeNet 
googlenet = models.googlenet(weights="IMAGENET1K_V1")

googlenet.aux1 = None
googlenet.aux2 = None
googlenet.aux_logits = False

googlenet.fc = nn.Linear(googlenet.fc.in_features, num_classes)

train_model(googlenet, "googlenet")

# 5️⃣ EfficientNet
# efficient = models.efficientnet_b0(weights="IMAGENET1K_V1")
# efficient.classifier[1] = nn.Linear(
#     efficient.classifier[1].in_features,
#     num_classes
# )
# train_model(efficient, "efficientnet")