
"""
==========================================================
PLANTAI - ENTRENAMIENTO DEL MODELO DE DETECCION DE CAFE
Arquitectura: YOLOv8n
Clases: roya, coco, minador
==========================================================
"""

from pathlib import Path
import shutil
import yaml
import torch

from ultralytics import YOLO

# ==========================================================
# 1. RUTAS DEL PROYECTO
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET_YAML = (
    ROOT / "dataset" / "processed" /
    "coffee_clean_v1" / "data.yaml"
)

MODELS_DIR = ROOT / "models"

RESULTS_DIR = (
    ROOT / "results" / "training" / "coffee"
)

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. PARAMETROS DE ENTRENAMIENTO
# ==========================================================

MODEL_NAME = "yolov8n.pt"

EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 4
WORKERS = 2

DEVICE = 0 if torch.cuda.is_available() else "cpu"

SEED = 42


# ==========================================================
# 3. VALIDAR DATASET
# ==========================================================

def validate_dataset():

    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"No se encuentra el archivo: {DATASET_YAML}"
        )

    with open(DATASET_YAML, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    expected_names = {
        0: "roya",
        1: "coco",
        2: "minador"
    }

    names = data.get("names", {})

    if isinstance(names, list):
        names = dict(enumerate(names))

    names = {
        int(key): str(value).lower()
        for key, value in names.items()
    }

    if data.get("nc") != 3 or names != expected_names:
        raise ValueError(
            f"Configuracion de clases incorrecta: {data}"
        )

    for split in ("train", "val", "test"):

        split_path = data.get(split)

        if not split_path:
            raise ValueError(
                f"No esta definida la particion {split}"
            )

        path = Path(split_path)

        if not path.is_absolute():
            path = DATASET_YAML.parent / path

        if not path.exists():
            raise FileNotFoundError(
                f"No existe la ruta de {split}: {path}"
            )

    print("\nDataset validado correctamente.")
    print("Clases:", names)

    return str(DATASET_YAML)


# ==========================================================
# 4. ENTRENAMIENTO
# ==========================================================

def train():

    print("\n" + "=" * 60)
    print("PLANTAI - ENTRENAMIENTO DE CAFE")
    print("=" * 60)

    print("\nCONFIGURACION")
    print("Modelo:", MODEL_NAME)
    print("Epocas:", EPOCHS)
    print("Resolucion:", IMAGE_SIZE)
    print("Batch:", BATCH_SIZE)
    print("Dispositivo:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Entrenamiento mediante CPU.")

    data_yaml = validate_dataset()

    print("\nCargando arquitectura YOLOv8n...")

    model = YOLO(MODEL_NAME)

    print("\nIniciando entrenamiento...")

    model.train(
        data=data_yaml,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,
        project=str(RESULTS_DIR),
        name="coffee_yolov8n",
        pretrained=True,
        optimizer="auto",
        seed=SEED,
        deterministic=True,
        patience=15,
        save=True,
        save_period=10,
        cache=False,
        amp=True,
        plots=True,
        verbose=True,
        close_mosaic=10,
        exist_ok=False
    )

    # ======================================================
    # 5. GUARDAR MODELO ENTRENADO
    # ======================================================

    best_weights = Path(model.trainer.best)
    last_weights = Path(model.trainer.last)

    if not best_weights.exists():
        raise FileNotFoundError(
            "No se encontro el mejor modelo entrenado."
        )

    best_destination = (
        MODELS_DIR / "coffee_yolov8n_best.pt"
    )

    shutil.copy2(
        best_weights,
        best_destination
    )

    if last_weights.exists():
        shutil.copy2(
            last_weights,
            MODELS_DIR / "coffee_yolov8n_last.pt"
        )

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO FINALIZADO")
    print("=" * 60)

    print("Mejor modelo:", best_destination)
    print("Ultimos pesos:", MODELS_DIR / "coffee_yolov8n_last.pt")
    print("Resultados:", RESULTS_DIR)

    print("\nPlantAI: primer modelo de cafe entrenado.")


# ==========================================================
# 6. EJECUCION PRINCIPAL
# ==========================================================

if __name__ == "__main__":
    train()
