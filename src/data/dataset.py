
"""
==========================================================
PLANTAI
Modulo de gestion de conjuntos de datos
Cultivos: Cafe y platano
==========================================================
"""

from pathlib import Path
from PIL import Image, UnidentifiedImageError

import torch
from torch.utils.data import Dataset

from src.data.preprocessing import get_eval_transform


# ==========================================================
# 1. CONFIGURACION DE RUTAS
# ==========================================================

# Directorio principal del proyecto
ROOT_DIR = Path(__file__).resolve().parents[2]

# Directorio de imagenes
DATASET_DIR = ROOT_DIR / "dataset" / "raw"

# Extensiones de imagen permitidas
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# Cultivos iniciales
CROPS = ["cafe", "platano"]


# ==========================================================
# 2. CLASE PRINCIPAL DEL DATASET
# ==========================================================

class PlantDataset(Dataset):

    def __init__(
        self,
        root_dir=DATASET_DIR,
        crop=None,
        transform=None
    ):

        self.root_dir = Path(root_dir)
        self.crop = crop

        # Transformaciones de imagen
        self.transform = transform or get_eval_transform()

        # Almacenamiento de imagenes y etiquetas
        self.samples = []

        # Clases encontradas
        self.classes = []

        self.class_to_idx = {}

        # Cargar informacion
        self._load_dataset()


    # ======================================================
    # 3. CARGAR IMAGENES DEL DATASET
    # ======================================================

    def _load_dataset(self):

        if not self.root_dir.exists():
            raise FileNotFoundError(
                f"No existe el directorio: {self.root_dir}"
            )

        # Identificar cultivos disponibles
        crop_dirs = sorted(
            path for path in self.root_dir.iterdir()
            if path.is_dir()
            and path.name.lower() in CROPS
        )

        if self.crop is not None:

            self.crop = self.crop.lower()

            if self.crop not in CROPS:
                raise ValueError(
                    f"Cultivo no permitido: {self.crop}"
                )

            crop_dirs = [
                path for path in crop_dirs
                if path.name.lower() == self.crop
            ]

        # Recorrer cultivos y enfermedades
        for crop_dir in crop_dirs:

            crop_name = crop_dir.name.lower()

            disease_dirs = sorted(
                path for path in crop_dir.iterdir()
                if path.is_dir()
            )

            for disease_dir in disease_dirs:

                disease_name = disease_dir.name.lower()

                # Etiqueta combinada: cultivo + enfermedad
                class_name = f"{crop_name}__{disease_name}"

                if class_name not in self.class_to_idx:

                    self.class_to_idx[class_name] = len(
                        self.classes
                    )

                    self.classes.append(class_name)

                label = self.class_to_idx[class_name]

                # Buscar fotografias
                for image_path in disease_dir.rglob("*"):

                    if (
                        image_path.is_file()
                        and image_path.suffix.lower()
                        in IMAGE_EXTENSIONS
                    ):

                        self.samples.append(
                            (image_path, label)
                        )

        if not self.samples:

            print(
                "ADVERTENCIA: No se encontraron imagenes."
            )

        else:

            print(
                f"Dataset cargado: {len(self.samples)} imagenes"
            )


    # ======================================================
    # 4. CONSULTAR CANTIDAD DE IMAGENES
    # ======================================================

    def __len__(self):

        return len(self.samples)


    # ======================================================
    # 5. OBTENER UNA IMAGEN Y SU ETIQUETA
    # ======================================================

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        try:

            image = Image.open(image_path).convert("RGB")

        except (OSError, UnidentifiedImageError) as error:

            raise RuntimeError(
                f"No se pudo leer la imagen: {image_path}"
            ) from error

        # Aplicar transformaciones
        image = self.transform(image)

        return image, label


    # ======================================================
    # 6. INFORMACION DEL DATASET
    # ======================================================

    def get_info(self):

        return {
            "total_images": len(self.samples),
            "total_classes": len(self.classes),
            "classes": self.classes,
            "class_to_idx": self.class_to_idx,
            "crops": CROPS
        }


# ==========================================================
# 7. PRUEBA DEL MODULO
# ==========================================================

if __name__ == "__main__":

    print("=" * 55)
    print("          PLANTAI - GESTION DE DATASET")
    print("=" * 55)

    dataset = PlantDataset()

    information = dataset.get_info()

    print("\nINFORMACION GENERAL")

    print(
        "Directorio:",
        DATASET_DIR
    )

    print(
        "Total de imagenes:",
        information["total_images"]
    )

    print(
        "Total de clases:",
        information["total_classes"]
    )

    print("\nCLASES IDENTIFICADAS")

    for class_name, label in dataset.class_to_idx.items():

        print(f"{label}: {class_name}")

    if len(dataset) > 0:

        image, label = dataset[0]

        print("\nPRUEBA DE CARGA")

        print("Dimensiones:", image.shape)

        print("Etiqueta:", label)

        print("Tipo de dato:", image.dtype)

    print("\nModulo de dataset finalizado.")
    print("=" * 55)
