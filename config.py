
# ==========================================================
# PLANTAI
# Sistema inteligente para la deteccion de enfermedades
# en plantas mediante inteligencia artificial
# ==========================================================

from pathlib import Path
import torch

# ==========================================================
# 1. INFORMACION GENERAL
# ==========================================================

PROJECT_NAME = "PlantAI"
PROJECT_VERSION = "0.1.0"

# Directorio principal del proyecto
BASE_DIR = Path(__file__).resolve().parent


# ==========================================================
# 2. DIRECTORIOS DEL PROYECTO
# ==========================================================

# Datos
DATASET_DIR = BASE_DIR / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw"
PROCESSED_DATA_DIR = DATASET_DIR / "processed"

# Modelos
MODELS_DIR = BASE_DIR / "models"

# Resultados
RESULTS_DIR = BASE_DIR / "results"

# Aplicacion
APP_DIR = BASE_DIR / "app"

# Codigo fuente
SRC_DIR = BASE_DIR / "src"

# ==========================================================
# 3. CULTIVOS INICIALES
# ==========================================================

CROPS = [
    "cafe",
    "platano"
]


# ==========================================================
# 4. CONFIGURACION DE IMAGENES
# ==========================================================

IMAGE_SIZE = 224

IMAGE_CHANNELS = 3

IMAGE_FORMAT = "RGB"


# ==========================================================
# 5. PARAMETROS DE ENTRENAMIENTO
# ==========================================================

BATCH_SIZE = 8

EPOCHS = 20

LEARNING_RATE = 0.001

RANDOM_SEED = 42

NUM_WORKERS = 2


# ==========================================================
# 6. CONFIGURACION DE HARDWARE
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================================
# 7. INFORMACION DEL SISTEMA
# ==========================================================

def show_configuration():

    print("=" * 55)
    print("                 PLANTAI")
    print("       CONFIGURACION DEL PROYECTO")
    print("=" * 55)

    print(f"Proyecto: {PROJECT_NAME}")
    print(f"Version: {PROJECT_VERSION}")

    print("\nDIRECTORIOS")
    print(f"Proyecto: {BASE_DIR}")
    print(f"Dataset: {DATASET_DIR}")
    print(f"Modelos: {MODELS_DIR}")
    print(f"Resultados: {RESULTS_DIR}")

    print("\nCULTIVOS")
    for crop in CROPS:
        print(f"- {crop}")

    print("\nENTRENAMIENTO")
    print(f"Tamano de imagen: {IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epocas: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    print("\nHARDWARE")
    print(f"Dispositivo: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        memoria = (
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3
        )

        print(f"Memoria GPU: {memoria:.2f} GB")

    else:

        print("GPU no disponible. Se utilizara CPU.")

    print("\nConfiguracion cargada correctamente.")
    print("=" * 55)


if __name__ == "__main__":
    show_configuration()
