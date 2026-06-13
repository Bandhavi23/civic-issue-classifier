import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


def build_model(model_name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if model_name == "resnet18":
        model = models.resnet18(weights=None if not pretrained else models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=None if not pretrained else models.ResNet50_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


def load_image(path: Path, input_size: int = 224) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img = Image.open(path).convert("RGB")
    return tfm(img).unsqueeze(0)


def infer(ckpt_path: Path, mapping_path: Path, image_path: Path, topk: int = 1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = torch.load(ckpt_path, map_location="cpu")
    model_name = bundle.get("model_name", "resnet18")
    num_classes = int(bundle.get("num_classes", 5))
    state_dict = bundle.get("state_dict", bundle)

    model = build_model(model_name, num_classes=num_classes, pretrained=False)
    # Strip possible 'model.' prefix
    if any(isinstance(k, str) and k.startswith("model.") for k in state_dict.keys()):
        state_dict = {k[len("model."):]: v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        print(f"[warn] Unexpected keys ignored in state_dict: {sorted(list(unexpected))[:10]}...")
    if missing:
        print(f"[warn] Missing keys when loading state_dict: {sorted(list(missing))[:10]}...")

    with mapping_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    if "id_to_label" in mapping:
        id_to_label = {int(k): v for k, v in mapping["id_to_label"].items()}
    else:
        # Fallback if flat mapping was saved
        id_to_label = {int(v): k for k, v in mapping.items()}

    model.to(device).eval()
    x = load_image(image_path).to(device)
    with torch.inference_mode():
        logits = model(x)
        probs = logits.softmax(dim=1).squeeze(0)
        confs, idxs = probs.topk(k=min(topk, probs.numel()))

    results = [(id_to_label.get(int(i), str(i)), float(c)) for c, i in zip(confs.tolist(), idxs.tolist())]
    return results


def main():
    ap = argparse.ArgumentParser(description="Classify a single image using a trained checkpoint")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--mapping", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--topk", type=int, default=1)
    args = ap.parse_args()

    results = infer(args.ckpt, args.mapping, args.image, args.topk)
    print("Prediction(s):")
    for label, conf in results:
        print(f"  {label}: {conf:.4f}")
    # Friendly one-line summary for the top-1 prediction
    if results:
        top1_label, top1_conf = results[0]
        print(f"Department: {top1_label} department")


if __name__ == "__main__":
    main()
