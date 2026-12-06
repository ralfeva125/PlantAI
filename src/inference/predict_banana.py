
"""
==========================================================
PLANTAI
Modulo de inferencia para clasificacion de platano
Arquitectura: MobileNetV3 Small
==========================================================
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.training.model import create_model


# ==========================================================
# CONFIGURACION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "banana_mobilenetv3_best.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 224

CLASS_NAMES = [
    "cordana",
    "healthy",
    "pestalotiopsis",
    "sigatoka"
]

# ==========================================================
# TRANSFORMACION DE IMAGEN
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================================
# CARGA DEL MODELO
# ==========================================================

_model = None
_model_classes = None


def load_banana_model():

    global _model, _model_classes

    if _model is not None:
        return _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el modelo: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    saved_classes = checkpoint["classes"]

    if list(saved_classes) != CLASS_NAMES:
        raise ValueError(
            "Las clases guardadas en el modelo no coinciden "
            "con las clases configuradas."
        )

    model = create_model(
        num_classes=len(saved_classes),
        pretrained=False,
        freeze_backbone=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    _model = model
    _model_classes = saved_classes

    return _model


# ==========================================================
# PREDICCION INDIVIDUAL
# ==========================================================

def predict_banana(image):

    """
    Recibe una imagen PIL y devuelve:
    - Clase predicha.
    - Confianza.
    - Probabilidades de todas las clases.
    """

    model = load_banana_model()

    if not isinstance(image, Image.Image):
        raise TypeError(
            "La entrada debe ser una imagen PIL."
        )

    image = image.convert("RGB")

    input_tensor = transform(image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    with torch.inference_mode():

        outputs = model(input_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )[0]

    predicted_index = int(
        torch.argmax(probabilities).item()
    )

    predicted_class = _model_classes[predicted_index]

    confidence = float(
        probabilities[predicted_index].item()
    )

    all_probabilities = {
        class_name: float(probabilities[index].item())
        for index, class_name in enumerate(_model_classes)
    }

    return {
        "crop": "platano",
        "predicted_class": predicted_class,
        "confidence": confidence,
        "confidence_percent": confidence * 100,
        "probabilities": all_probabilities,
        "device": str(DEVICE)
    }
