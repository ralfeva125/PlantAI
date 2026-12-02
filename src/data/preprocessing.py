
# ============================================================
# PLANTAI
# Modulo de procesamiento de imagenes
# Cafe y platano
# ============================================================

from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from config import IMAGE_SIZE


# ============================================================
# 1. CONFIGURACION DE NORMALIZACION
# ============================================================

# Valores estandar de ImageNet.
# Se utilizaran como referencia para trabajar posteriormente
# con modelos de aprendizaje por transferencia.

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================
# 2. CARGAR Y VALIDAR UNA IMAGEN
# ============================================================

def load_image(image_path):
    """
    Abre una imagen y la convierte al formato RGB.

    Args:
        image_path: Ruta de la fotografia.

    Returns:
        Imagen PIL en formato RGB.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"No se encontro la imagen: {image_path}"
        )

    try:
        with Image.open(image_path) as image:
            return image.convert("RGB")

    except UnidentifiedImageError as error:
        raise ValueError(
            f"El archivo no es una imagen valida: {image_path}"
        ) from error


# ============================================================
# 3. TRANSFORMACIONES PARA ENTRENAMIENTO
# ============================================================

def get_train_transform():
    """
    Prepara las imagenes utilizadas durante el entrenamiento.

    Incluye:
    - Redimensionamiento.
    - Volteo horizontal aleatorio.
    - Rotacion moderada.
    - Conversion a tensor.
    - Normalizacion.
    """

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


# ============================================================
# 4. TRANSFORMACIONES PARA VALIDACION Y PREDICCION
# ============================================================

def get_eval_transform():
    """
    Prepara imagenes para validacion y prediccion.

    No aplica modificaciones aleatorias.
    """

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


# ============================================================
# 5. PREPARAR UNA IMAGEN PARA PYTORCH
# ============================================================

def prepare_image(image_path):
    """
    Carga una fotografia y la convierte en un tensor
    listo para ingresar al modelo de inteligencia artificial.

    Returns:
        Tensor con dimensiones [1, 3, IMAGE_SIZE, IMAGE_SIZE].
    """

    image = load_image(image_path)

    transform = get_eval_transform()

    image_tensor = transform(image)

    # Agregar dimension del lote (batch)
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor


# ============================================================
# 6. INFORMACION DEL MODULO
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("PLANTAI - PROCESAMIENTO DE IMAGENES")
    print("=" * 55)

    print(f"Tamaño de imagen: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print("Formato de entrada: RGB")
    print("Canales de color: 3")
    print("Normalizacion: ImageNet")

    print("\nModulo cargado correctamente.")
    print("Listo para procesar imagenes de cafe y platano.")
