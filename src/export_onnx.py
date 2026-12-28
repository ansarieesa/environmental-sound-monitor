import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet18


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "model" / "best_model.pth"
LABELS_PATH = PROJECT_DIR / "model" / "labels.json"
ONNX_PATH = PROJECT_DIR / "model" / "model.onnx"


# ============================================================
# INPUT CONFIGURATION
# ============================================================

NUM_CHANNELS = 3
N_MELS = 128
TIME_FRAMES = 173


# ============================================================
# LOAD LABELS
# ============================================================

with open(LABELS_PATH, "r") as f:
    labels = json.load(f)


NUM_CLASSES = len(labels)


print("Classes:")
print(labels)
print()


# ============================================================
# BUILD RESNET18
# ============================================================

model = resnet18(weights=None)

model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )
)


# ============================================================
# LOAD TRAINED WEIGHTS
# ============================================================

print("Loading trained weights...")

state_dict = torch.load(
    MODEL_PATH,
    map_location="cpu"
)

model.load_state_dict(state_dict)

model.eval()

print("Model loaded successfully.")
print()


# ============================================================
# CREATE DUMMY INPUT
# ============================================================

dummy_input = torch.randn(
    1,
    NUM_CHANNELS,
    N_MELS,
    TIME_FRAMES
)

print(
    "Dummy input shape:",
    tuple(dummy_input.shape)
)

print()


# ============================================================
# EXPORT TO ONNX
# ============================================================

print("Exporting model to ONNX...")

torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    input_names=["audio_features"],
    output_names=["class_logits"],
    opset_version=18,
    dynamo=True
)

print()
print("ONNX export completed successfully.")
print()
print("Saved to:")
print(ONNX_PATH)