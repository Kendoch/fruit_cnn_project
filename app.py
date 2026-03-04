import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import torch.nn as nn
import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

device = torch.device("cpu")

MODEL_PATH = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/models"
PRICE_JSON = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/prices.json"
EVAL_JSON = "/Users/tima/Downloads/Telegram Desktop/hack/pythorch/fruit_cnn_project/evaluation_results.json"

# ---------- Загрузка цен ----------
with open(PRICE_JSON) as f:
    price_dict = json.load(f)

# ---------- Загрузка метрик ----------
with open(EVAL_JSON) as f:
    evaluation_results = json.load(f)

# ---------- UI ----------
st.title("Fruit & Vegetable Recognition System")

model_name = st.selectbox(
    "Choose Model",
    ["resnet50", "alexnet", "vgg16", "googlenet", "efficientnet"]
)

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])

# ---------- Transform ----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# ---------- Загрузка модели ----------
def load_model(name, num_classes):
    if name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "alexnet":
        model = models.alexnet(weights=None)
        model.classifier[6] = nn.Linear(4096, num_classes)

    elif name == "vgg16":
        model = models.vgg16(weights=None)
        model.classifier[6] = nn.Linear(4096, num_classes)

    elif name == "googlenet":
        model = models.googlenet(weights=None, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "efficientnet":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes
        )

    model.load_state_dict(
        torch.load(f"{MODEL_PATH}/{name}.pth", map_location=device)
    )

    model.eval()
    return model


if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image")

    img_tensor = transform(image).unsqueeze(0)

    class_names = list(price_dict.keys())
    num_classes = len(class_names)

    model = load_model(model_name, num_classes)

    with torch.no_grad():
        outputs = model(img_tensor)


        probabilities = torch.softmax(outputs, dim=1)[0]

    # ---------- TOP 1 ----------
    top1_idx = torch.argmax(probabilities).item()
    top1_class = class_names[top1_idx]
    top1_prob = probabilities[top1_idx].item()
    top1_price = price_dict[top1_class]

    st.header("🥇 Top-1 Prediction")
    st.write(f"**Product:** {top1_class}")
    st.write(f"**Confidence:** {top1_prob:.4f}")
    st.write(f"**Price:** {top1_price} ₸")

    # ---------- TOP 5 ----------
    st.header("📊 Top-5 Predictions")

    top5 = torch.topk(probabilities, 5)
    top5_classes = [class_names[i] for i in top5.indices]
    top5_probs = top5.values.numpy()

    fig, ax = plt.subplots()
    ax.barh(top5_classes[::-1], top5_probs[::-1])
    ax.set_xlabel("Probability")
    st.pyplot(fig)

    # ---------- МЕТРИКИ ----------
    st.header("📈 Model Evaluation Metrics")

    metrics = evaluation_results[model_name]

    st.write(f"Top-1 Accuracy: {metrics['top1_accuracy']:.4f}")
    st.write(f"Top-5 Accuracy: {metrics['top5_accuracy']:.4f}")
    st.write(f"MAE (Price): {metrics['mae']:.4f}")
    st.write(f"RMSE (Price): {metrics['rmse']:.4f}")
    st.write(f"Inference time per image: {metrics['inference_time']:.6f} sec")
    st.write(f"Model size: {metrics['model_size_mb']:.2f} MB")

    st.subheader("Precision / Recall / F1 per class")

    for cls in metrics['report']:
        if cls.isdigit():
            st.write(
                f"Class {cls} → "
                f"P: {metrics['report'][cls]['precision']:.2f}, "
                f"R: {metrics['report'][cls]['recall']:.2f}, "
                f"F1: {metrics['report'][cls]['f1-score']:.2f}"
            )
    st.header("📊 Confusion Matrix")

    cm = np.array(metrics["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    st.pyplot(fig)

    st.header("📈 Precision / Recall / F1 per Class")

    precisions = []
    recalls = []
    f1_scores = []

    for cls in metrics["report"]:
        if cls.isdigit():
            precisions.append(metrics["report"][cls]["precision"])
            recalls.append(metrics["report"][cls]["recall"])
            f1_scores.append(metrics["report"][cls]["f1-score"])

    x = np.arange(len(precisions))

    fig2, ax2 = plt.subplots(figsize=(8,5))
    ax2.bar(x - 0.2, precisions, width=0.2, label="Precision")
    ax2.bar(x, recalls, width=0.2, label="Recall")
    ax2.bar(x + 0.2, f1_scores, width=0.2, label="F1")

    ax2.set_xticks(x)
    ax2.set_xticklabels(class_names, rotation=45)
    ax2.legend()

    st.pyplot(fig2)


    import streamlit as st

    st.header("📊 Model Comparison")

    comparison_data = []

    for m in evaluation_results:
        comparison_data.append({
            "Model": m,
            "Top1": evaluation_results[m]["top1_accuracy"],
            "Top5": evaluation_results[m]["top5_accuracy"],
            "MAE": evaluation_results[m]["mae"],
            "RMSE": evaluation_results[m]["rmse"],
            "Inference time per image": evaluation_results[m]["inference_time"], 
            "Model size": evaluation_results[m]["model_size_mb"] 
        })

    st.dataframe(comparison_data)