import io
import json
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import models, transforms

# ---- Configuration: set your trained checkpoint and mapping paths ----
BASE_DIR = Path(__file__).parent.resolve()
CKPT_PATH = BASE_DIR / "outputs_5cls_sanitation" / "best.ckpt"
MAPPING_PATH = BASE_DIR / "outputs_5cls_sanitation" / "label_mapping.json"
MODEL_NAME_DEFAULT = "resnet18"
INPUT_SIZE = 224

app = FastAPI(title="Civic Classifier API", version="1.0")

# Allow local dev frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev: allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


def load_bundle(ckpt_path: Path):
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return torch.load(ckpt_path, map_location="cpu")


def load_mapping(mapping_path: Path):
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Mapping not found: {mapping_path}")
    with mapping_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    if "id_to_label" in mapping:
        id_to_label = {int(k): v for k, v in mapping["id_to_label"].items()}
    else:
        id_to_label = {int(v): k for k, v in mapping.items()}
    return id_to_label


def load_image_bytes(content: bytes, input_size: int = INPUT_SIZE) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img = Image.open(io.BytesIO(content)).convert("RGB")
    return tfm(img).unsqueeze(0)


# ---- Load model at startup ----
_bundle = load_bundle(CKPT_PATH)
_model_name = _bundle.get("model_name", MODEL_NAME_DEFAULT)
_num_classes = int(_bundle.get("num_classes", 5))
_state_dict = _bundle.get("state_dict", _bundle)

_model = build_model(_model_name, num_classes=_num_classes, pretrained=False)
# Strip possible prefix
if any(isinstance(k, str) and k.startswith("model.") for k in _state_dict.keys()):
    _state_dict = {k[len("model."):]: v for k, v in _state_dict.items()}
missing, unexpected = _model.load_state_dict(_state_dict, strict=False)
if unexpected:
    print(f"[warn] Unexpected keys ignored in state_dict: {sorted(list(unexpected))[:10]}...")
if missing:
    print(f"[warn] Missing keys when loading state_dict: {sorted(list(missing))[:10]}...")
_model.eval()
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model.to(_device)

_id_to_label = load_mapping(MAPPING_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model": _model_name, "num_classes": _num_classes}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        content = await file.read()
        x = load_image_bytes(content).to(_device)
        with torch.inference_mode():
            logits = _model(x)
            probs = logits.softmax(dim=1).squeeze(0)
            conf, idx = torch.max(probs, dim=0)
        label = _id_to_label.get(int(idx.item()), str(int(idx.item())))
        return {
            "label": label,
            "confidence": float(conf.item()),
            "friendly": f"Department: {label} department",
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# To run: uvicorn server:app --host 0.0.0.0 --port 8000
