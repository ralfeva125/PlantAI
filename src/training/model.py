
"""
==========================================================
PLANTAI
Modulo de arquitectura de inteligencia artificial
Clasificacion de enfermedades en cafe y platano
==========================================================
"""

import torch
import torch.nn as nn

from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights

from config import IMAGE_SIZE


# ==========================================================
# 1. CONFIGURACION DEL MODELO
# ==========================================================

MODEL_NAME = "MobileNetV3_Small"

INPUT_CHANNELS = 3

INPUT_SIZE = IMAGE_SIZE

# Numero de clases definido por el dataset
DEFAULT_NUM_CLASSES = 6

# Dispositivo de procesamiento
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================================
# 2. CONSTRUIR MODELO
# ==========================================================

def create_model(
    num_classes,
    pretrained=True,
    freeze_backbone=False
):
    """
    Construye la arquitectura neuronal de PlantAI.

    Parametros:
        num_classes: cantidad de clases de salida.
        pretrained: utilizar pesos previamente entrenados.
        freeze_backbone: congelar las capas convolucionales.

    Retorna:
        Modelo MobileNetV3 Small adaptado a PlantAI.
    """

    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError(
            "El modelo necesita al menos dos clases."
        )

    # Seleccionar pesos previamente entrenados
    weights = (
        MobileNet_V3_Small_Weights.DEFAULT
        if pretrained
        else None
    )

    # Crear arquitectura base
    model = models.mobilenet_v3_small(
        weights=weights
    )

    # Congelar capas convolucionales si se solicita
    if freeze_backbone:

        for parameter in model.features.parameters():
            parameter.requires_grad = False

    # Obtener cantidad de entradas del clasificador
    input_features = model.classifier[3].in_features

    # Sustituir capa final
    model.classifier[3] = nn.Linear(
        input_features,
        num_classes
    )

    return model


# ==========================================================
# 3. OBTENER INFORMACION DEL MODELO
# ==========================================================

def get_model_info(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    frozen_parameters = (
        total_parameters - trainable_parameters
    )

    return {
        "architecture": MODEL_NAME,
        "input_size": INPUT_SIZE,
        "input_channels": INPUT_CHANNELS,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": frozen_parameters,
        "device": str(DEVICE)
    }


# ==========================================================
# 4. PREPARAR MODELO PARA ENTRENAMIENTO
# ==========================================================

def prepare_model(
    num_classes,
    pretrained=True,
    freeze_backbone=False
):

    model = create_model(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )

    model = model.to(DEVICE)

    return model


# ==========================================================
# 5. PRUEBA DE FUNCIONAMIENTO
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("              PLANTAI - ARQUITECTURA")
    print("=" * 60)

    print("\nCONFIGURACION")

    print("Arquitectura:", MODEL_NAME)
    print("Resolucion:", INPUT_SIZE, "x", INPUT_SIZE)
    print("Canales:", INPUT_CHANNELS)
    print("Dispositivo:", DEVICE)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    else:

        print("GPU no disponible. Se utilizara CPU.")

    print("\nCONSTRUYENDO MODELO...")

    # Prueba inicial sin descargar pesos externos
    model = prepare_model(
        num_classes=DEFAULT_NUM_CLASSES,
        pretrained=False,
        freeze_backbone=False
    )

    information = get_model_info(model)

    print("\nINFORMACION DE LA RED")

    print(
        "Parametros totales:",
        f"{information['total_parameters']:,}"
    )

    print(
        "Parametros entrenables:",
        f"{information['trainable_parameters']:,}"
    )

    print(
        "Parametros congelados:",
        f"{information['frozen_parameters']:,}"
    )

    # Crear imagen simulada para comprobar la red
    print("\nREALIZANDO PRUEBA DE PREDICCION...")

    dummy_input = torch.randn(
        1,
        INPUT_CHANNELS,
        INPUT_SIZE,
        INPUT_SIZE,
        device=DEVICE
    )

    model.eval()

    with torch.no_grad():

        output = model(dummy_input)

    print("\nRESULTADOS")

    print("Entrada:", tuple(dummy_input.shape))

    print("Salida:", tuple(output.shape))

    print("Tipo de salida:", output.dtype)

    assert output.shape == (1, DEFAULT_NUM_CLASSES)

    print("\nMODELO FUNCIONANDO CORRECTAMENTE")

    print("=" * 60)
