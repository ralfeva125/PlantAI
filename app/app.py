from pathlib import Path
import base64
from io import BytesIO
from datetime import datetime
from collections import Counter
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape

import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as PDFImage, PageBreak, KeepTogether
)


# =========================================================
# CONFIGURACIÓN
# =========================================================
ROOT = Path(__file__).resolve().parents[1]
MODEL_COFFEE = ROOT / "models" / "coffee_yolov8n_best.pt"
BANNER_PATH = ROOT / "assets" / "plantai_hero_banner.jpg"
LOGO_PATH = ROOT / "assets" / "plantai_logo.png"
MAX_IMAGES = 20
CLASS_NAMES = ["roya", "coco", "minador"]
GREEN = "#176b38"
# Paleta fija para mantener la misma identidad visual en gráficos e informes.
CLASS_COLORS = {
    "roya": "#D94848",      # rojo
    "coco": "#E5A52E",      # amarillo / naranja
    "minador": "#269B65",   # verde
}

st.set_page_config(
    page_title="PlantAI | Inteligencia agrícola",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# DISEÑO VISUAL
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root { --forest:#123d2b; --leaf:#28764b; --lime:#b8d86a; --paper:#f5f7f1; --ink:#20352a; --muted:#718176; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(180deg,#f3f7ef 0%,#f7f8f5 44%,#f2f5ef 100%); color:var(--ink); }
header[data-testid="stHeader"] { background:rgba(245,248,242,.88); }
.block-container { max-width:1580px; padding:1.1rem 2.1rem 3.2rem; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#102f23 0%,#174632 55%,#1b5639 100%); border-right:1px solid rgba(255,255,255,.08); }
[data-testid="stSidebar"] * { color:#edf5e9; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] label { color:#d5e8d6 !important; font-weight:700; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div { background:#f8fbf5 !important; color:#20352a !important; border:1px solid #d8e8d7 !important; border-radius:12px !important; min-height:45px; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-testid="stSelectbox"] input { color:#20352a !important; -webkit-text-fill-color:#20352a !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg { fill:#286444 !important; }
.sidebar-nav-item { display:flex; align-items:center; gap:11px; padding:11px 13px; margin:6px 0; border-radius:11px; color:#dcebdd; font-size:13px; font-weight:650; background:rgba(255,255,255,.055); border:1px solid rgba(255,255,255,.07); }
.sidebar-nav-item.active { background:rgba(184,216,106,.16); border-color:rgba(184,216,106,.35); color:#e6f4c8; }
.sidebar-nav-icon { width:23px; text-align:center; font-size:16px; }
.sidebar-card { background:rgba(255,255,255,.085); border:1px solid rgba(255,255,255,.14); padding:15px; border-radius:15px; margin:9px 0 13px; }
.sidebar-caption { color:#c6d9cb; font-size:12px; line-height:1.65; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.16); }
.plantai-topline { display:flex; align-items:center; justify-content:space-between; gap:12px; margin:0 0 13px; color:#60766a; font-size:12px; font-weight:700; letter-spacing:1.3px; text-transform:uppercase; }
.plantai-status { display:inline-flex; align-items:center; gap:7px; padding:7px 12px; border:1px solid #d8e6d7; border-radius:30px; background:#fff; color:#286444; letter-spacing:.2px; text-transform:none; }
.plantai-dot { width:8px;height:8px;border-radius:50%;background:#55a96c;box-shadow:0 0 0 4px #e7f3e7; }
.plantai-hero { position:relative; overflow:hidden; display:flex; align-items:center; justify-content:space-between; gap:25px; min-height:245px; padding:34px 40px; margin:0 0 27px; border-radius:25px; color:#fff; background:radial-gradient(circle at 83% 25%,rgba(190,220,111,.32),transparent 24%),radial-gradient(circle at 73% 100%,rgba(75,151,91,.42),transparent 34%),linear-gradient(112deg,#102f23 0%,#185538 55%,#397d4d 100%); box-shadow:0 18px 42px rgba(24,70,43,.16); }
.plantai-hero:after { content:'☘'; position:absolute; right:10%; top:-78px; font-size:330px; line-height:1; color:rgba(226,246,203,.075); transform:rotate(-22deg); pointer-events:none; }
.hero-copy { position:relative; z-index:1; max-width:760px; }
.plantai-kicker { color:#cce5b0; font-size:11px; font-weight:800; letter-spacing:2.3px; text-transform:uppercase; }
.plantai-heading { font-family:'Manrope',sans-serif; font-size:clamp(42px,5vw,64px); font-weight:800; line-height:1; letter-spacing:-2.5px; margin:12px 0 13px; }
.plantai-description { font-size:16px; line-height:1.65; color:#e4efe3; max-width:690px; margin:0; }
.hero-aside { position:relative; z-index:1; min-width:210px; padding:19px 21px; border:1px solid rgba(255,255,255,.22); border-radius:19px; background:rgba(255,255,255,.10); backdrop-filter:blur(8px); }
.hero-aside-label { color:#d1e5cf; font-size:11px; text-transform:uppercase; letter-spacing:1.2px; font-weight:700; }
.hero-aside-value { font-family:'Manrope',sans-serif; font-size:27px; font-weight:800; margin:5px 0 2px; }
.hero-aside-note { color:#e0ecdc; font-size:12px; }
.section-intro { margin:5px 0 16px; }
.section-eyebrow { color:#568066; font-size:11px; letter-spacing:1.6px; text-transform:uppercase; font-weight:800; }
.section-heading { color:#173e2b; font-family:'Manrope',sans-serif; font-size:27px; font-weight:800; margin:3px 0 4px; }
.section-caption { color:#738176; font-size:14px; }
div[data-testid="stMetric"] { background:linear-gradient(145deg,#fff,#f9fbf7); border:1px solid #e0e9dd; padding:17px 18px; border-radius:17px; box-shadow:0 5px 16px rgba(32,67,42,.045); }
div[data-testid="stMetricLabel"] { color:#6c7e70; font-weight:600; }
div[data-testid="stMetricValue"] { color:#173e2b; font-family:'Manrope',sans-serif; font-weight:800; }
.stButton > button, .stDownloadButton > button { background:linear-gradient(110deg,#1d6540,#2e8050); color:white; border:0; border-radius:12px; font-weight:750; min-height:46px; box-shadow:0 5px 13px rgba(28,100,62,.14); transition:all .18s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { background:linear-gradient(110deg,#164b32,#246c43); color:white; transform:translateY(-1px); box-shadow:0 8px 17px rgba(28,100,62,.2); }
div[data-testid="stFileUploader"] { background:#fff; border:1.5px dashed #a8c6a8; border-radius:17px; padding:17px; }
div[data-testid="stRadio"] > label { font-weight:800; color:#294b36; }
div[role="radiogroup"] { gap:12px; }
div[role="radiogroup"] label { background:#fff; border:1px solid #dce8da; border-radius:12px; padding:10px 15px; }
[data-testid="stExpander"] { background:#fff; border:1px solid #e0e9dd; border-radius:14px; overflow:hidden; }
.stAlert { border-radius:13px; }
hr { border-color:#e1e9df; }
footer { visibility:hidden; }

/* PLANTAI SIDEBAR - diseño inspirado en la referencia aprobada */
[data-testid="stSidebar"] {
  width:315px !important; min-width:315px !important;
  background:
    radial-gradient(ellipse at 12% 0%, rgba(40,132,65,.38), transparent 32%),
    linear-gradient(180deg,#063d25 0%,#06452a 52%,#06351f 100%) !important;
  border-right:1px solid rgba(198,235,164,.18);
  position:relative;
}
[data-testid="stSidebar"] > div:first-child { padding-top:1rem; }
[data-testid="stSidebar"] .stRadio > label { display:none; }
[data-testid="stSidebar"] [role="radiogroup"] { display:flex; flex-direction:column; gap:8px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  width:100%; min-height:48px; padding:11px 13px !important; border-radius:14px !important;
  background:linear-gradient(100deg,rgba(255,255,255,.075),rgba(255,255,255,.035)) !important;
  border:1px solid rgba(216,244,218,.13) !important; transition:all .18s ease;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.035);
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background:rgba(117,202,59,.16) !important; border-color:rgba(177,232,72,.55) !important;
  transform:translateX(2px);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:linear-gradient(100deg,#a6e51c 0%,#72c900 100%) !important;
  border:1px solid #b7f24b !important;
  box-shadow:inset 0 0 0 1px rgba(255,255,255,.18),0 5px 17px rgba(95,190,0,.23) !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label p { color:#f5fff1 !important; font-weight:800; font-size:13px; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:#143d20 !important; }
[data-testid="stSidebar"] [role="radiogroup"] label [data-testid="stMarkdownContainer"] p { margin:0; }
.sidebar-brand-card {
  position:relative; overflow:hidden; padding:15px 14px 13px; margin:4px 1px 23px;
  border-radius:22px;
  background:linear-gradient(145deg,rgba(255,255,255,.13),rgba(255,255,255,.055));
  border:1px solid rgba(225,246,226,.2);
  box-shadow:0 12px 28px rgba(3,24,15,.16),inset 0 1px 0 rgba(255,255,255,.08);
}
.sidebar-brand-card:before {
  content:""; position:absolute; top:-17px; left:-4%; width:108%; height:8px;
  background:linear-gradient(90deg,#c5f51d,#69c900,#d2fa32);
  border-radius:0 0 55% 55%; box-shadow:0 3px 14px rgba(157,235,20,.24);
}
.sidebar-brand-row { display:block; }
.sidebar-brand-logo {
  display:block; width:100%; max-width:100%; height:auto; object-fit:contain;
  background:#fff; padding:6px 9px; border-radius:12px; box-sizing:border-box;
  filter:none;
}
.sidebar-brand-subtitle {
  color:#e7f4df; text-align:center; font-size:11px; font-weight:700;
  margin:5px 0 0; letter-spacing:.2px;
}
.sidebar-brand-rule { height:1px; background:rgba(225,244,226,.2); margin:13px 0 10px; }
.sidebar-brand-foot {
  display:flex; align-items:center; justify-content:space-between; gap:7px;
  color:#eff8e9; font-size:9px; font-weight:850; letter-spacing:1.05px; text-transform:uppercase;
}
.sidebar-brand-live { color:#c5f34b; white-space:nowrap; }
.sidebar-section-label {
  display:flex; align-items:center; gap:8px; font-size:10px; letter-spacing:1.55px;
  color:#c3ed42; font-weight:900; margin:0 0 11px; text-transform:uppercase;
}
.sidebar-section-label .side-heading-icon { color:#a8ec19; font-size:17px; letter-spacing:0; }
.sidebar-model-card {
  background:linear-gradient(145deg,rgba(28,139,68,.42),rgba(255,255,255,.075));
  border:1px solid rgba(169,235,90,.34); padding:15px; border-radius:18px;
  margin:9px 0 13px; box-shadow:0 8px 22px rgba(4,24,14,.15),inset 0 1px 0 rgba(255,255,255,.07);
}
.sidebar-model-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
.sidebar-model-status {
  color:#efffd5; background:linear-gradient(100deg,#5eaf18,#91d51b);
  border:1px solid rgba(206,255,118,.3); border-radius:20px; padding:5px 10px;
  font-size:9px; font-weight:900; letter-spacing:.8px; box-shadow:0 0 13px rgba(135,218,26,.18);
}
.sidebar-class-pills { display:flex; flex-wrap:wrap; gap:7px; margin-top:13px; }
.sidebar-class-pill {
  padding:6px 10px; border-radius:20px; color:#f3f8ed;
  background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.07);
  font-size:10px; font-weight:800;
}
.sidebar-class-pill.roya:before { content:'● '; color:#ff384b; }
.sidebar-class-pill.coco:before { content:'● '; color:#ffbd19; }
.sidebar-class-pill.minador:before { content:'● '; color:#16d17c; }
.sidebar-footer-photo {
  height:150px; margin:18px -1rem -1rem; position:relative; overflow:hidden;
  background:linear-gradient(180deg,#06351f 0%,rgba(6,53,31,.08) 28%,rgba(6,53,31,.02) 100%),
    url('assets/sidebar_coffee_footer.jpg') center 45%/cover no-repeat;
  border-top:2px solid rgba(176,232,45,.55);
  border-radius:46% 0 0 0 / 15% 0 0 0;
}
.sidebar-footer-photo:before {
  content:""; position:absolute; top:-24px; left:-8%; width:120%; height:48px;
  border-top:5px solid #9be512; border-radius:50%; transform:rotate(-4deg);
  box-shadow:0 -7px 0 -3px rgba(193,244,46,.8);
}
.sidebar-caption { color:#d5ead7; font-size:12px; line-height:1.65; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.17); }
[data-testid="stSidebar"] [data-testid="stSelectbox"] label { color:#f0f8e9 !important; font-weight:750; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background:#f8fbf5 !important; color:#20352a !important; border:1px solid #d8e8d7 !important;
  border-radius:12px !important; min-height:43px;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] label,
[data-testid="stSidebar"] [data-testid="stSelectbox"] label p {
  color:#f0f8e9 !important; -webkit-text-fill-color:#f0f8e9 !important; font-weight:750 !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] * {
  color:#20352a !important; -webkit-text-fill-color:#20352a !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg { fill:#286444 !important; }
.sidebar-top-wave { height:26px; margin:-13px -1rem 10px; position:relative; overflow:hidden; }
.sidebar-top-wave:before {
  content:""; position:absolute; left:-8%; top:-30px; width:118%; height:48px;
  border-bottom:7px solid #9be512; border-radius:0 0 52% 48%; transform:rotate(-2deg);
  box-shadow:0 5px 0 -2px rgba(197,244,42,.8),0 8px 18px rgba(133,220,16,.18);
}
.sidebar-top-wave:after {
  content:""; position:absolute; right:4%; top:0; width:42%; height:5px;
  background:linear-gradient(90deg,transparent,#b9ed25,#65c900); border-radius:0 0 70% 70%;
}
.sidebar-footer-photo { min-height:190px; }

</style>
""", unsafe_allow_html=True)



# =========================================================
# MODELO Y FUNCIONES DE IMAGEN
# =========================================================
@st.cache_resource
def load_coffee_model():
    if not MODEL_COFFEE.exists():
        raise FileNotFoundError(f"No se encontró el modelo: {MODEL_COFFEE}")
    return YOLO(str(MODEL_COFFEE))


def image_to_bytes(image, fmt="JPEG"):
    buffer = BytesIO()
    if fmt.upper() in ("JPEG", "JPG"):
        image.convert("RGB").save(buffer, format="JPEG", quality=92)
    else:
        image.save(buffer, format=fmt)
    return buffer.getvalue()


def analyze_one(model, uploaded, confidence, device):
    """Procesa una imagen por llamada; evita acumular imágenes en GPU."""
    original = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
    prediction = model.predict(
        source=original, imgsz=640, conf=confidence,
        device=device, verbose=False
    )[0]
    annotated = Image.fromarray(prediction.plot()[:, :, ::-1])
    detections = []
    if prediction.boxes is not None:
        for box in prediction.boxes:
            class_id = int(box.cls[0].item())
            detections.append({
                "class": str(model.names[class_id]),
                "confidence": float(box.conf[0].item()),
            })
    detections.sort(key=lambda item: item["confidence"], reverse=True)
    counts = Counter(item["class"] for item in detections)
    return {
        "filename": uploaded.name,
        "date": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "confidence": confidence,
        "detections": detections,
        "counts": dict(counts),
        "total": len(detections),
        "width": original.width,
        "height": original.height,
        "original": image_to_bytes(original),
        "annotated": image_to_bytes(annotated),
    }


def aggregate_counts(results):
    combined = Counter()
    for item in results:
        combined.update(item["counts"])
    return combined


# =========================================================
# INTERPRETACIÓN TÉCNICA Y RECOMENDACIONES
# =========================================================
def technical_interpretation(item):
    """Genera orientación de seguimiento sin convertir detecciones en diagnóstico."""
    counts = {name: int(item.get("counts", {}).get(name, 0)) for name in CLASS_NAMES}
    detections = item.get("detections", [])
    total = int(item.get("total", 0))
    confidence = float(item.get("confidence", 0.35))

    class_details = []
    for name in CLASS_NAMES:
        values = [d["confidence"] for d in detections if d.get("class") == name]
        if counts[name] > 0:
            avg = sum(values) / len(values) if values else 0.0
            class_details.append({"class": name, "count": counts[name], "mean_confidence": avg})

    if total == 0:
        status = "Sin detecciones por encima del umbral"
        interpretation = (
            "El modelo no localizó regiones que superaran el umbral de confianza "
            f"configurado ({confidence:.0%}) para las clases roya, coco o minador. "
            "Este resultado describe únicamente la salida del modelo en esta fotografía; "
            "no permite certificar que la hoja o el lote estén libres de afectaciones."
        )
        recommendations = [
            "Complementar la evaluación con un muestreo de otras hojas de la misma planta y de diferentes plantas del lote.",
            "Revisar ambas caras de la hoja, especialmente zonas con cambios de color, galerías, manchas o deformaciones.",
            "Si existen síntomas visibles que el sistema no marcó, tomar nuevas fotografías con luz uniforme, enfoque nítido y la hoja completa.",
            "Registrar fecha, lote y ubicación del muestreo para comparar observaciones posteriores."
        ]
        review_level = "Muestreo complementario"
    else:
        status = "Hallazgos visuales para verificación en campo"
        names = ", ".join(d["class"] for d in class_details)
        interpretation = (
            f"Se localizaron {total} regiones visuales distribuidas en las clases: {names}. "
            "La cantidad corresponde a cajas/regiones predichas y no necesariamente a lesiones "
            "independientes, plantas afectadas ni severidad. Las puntuaciones de confianza "
            "expresan la respuesta del modelo, no la probabilidad de que exista una enfermedad."
        )
        recommendations = [
            "Priorizar la inspección presencial de la hoja analizada y confirmar que los rasgos visibles correspondan a la clase señalada.",
            "Para la clase roya, revisar ambas caras de la hoja y buscar signos compatibles, como áreas cloróticas y pústulas anaranjadas; solicitar validación técnica si hay duda.",
            "Para la clase minador, comprobar visualmente la presencia de galerías serpenteantes y, cuando sea posible, actividad reciente dentro de la hoja.",
            "Para la clase coco, contrastar el hallazgo con la guía de etiquetado y las referencias usadas en el proyecto; no inferir especie ni tratamiento únicamente por el nombre de la clase.",
            "Registrar lote, planta, fecha y evidencia fotográfica. Ampliar el muestreo antes de estimar la distribución del problema en el cultivo.",
            "No aplicar productos fitosanitarios ni realizar podas o eliminación de hojas basándose exclusivamente en esta predicción; confirmar primero con asistencia agronómica."
        ]
        review_level = "Revisión de campo recomendada"

    return {
        "status": status,
        "interpretation": interpretation,
        "recommendations": recommendations,
        "class_details": class_details,
        "review_level": review_level,
        "total": total,
    }


def add_technical_interpretation_pdf(story, styles, item, heading="Interpretación técnica y recomendaciones"):
    report = technical_interpretation(item)
    story.append(Paragraph(escape(heading), styles["PlantHead"]))
    story.append(Paragraph(f"<b>Estado de revisión:</b> {escape(report['review_level'])}", styles["PlantBody"]))
    story.append(Paragraph(escape(report["interpretation"]), styles["PlantBody"]))
    if report["class_details"]:
        rows = [["Clase del modelo", "Regiones", "Confianza media"]]
        for detail in report["class_details"]:
            rows.append([detail["class"].capitalize(), str(detail["count"]), f"{detail['mean_confidence']:.1%}"])
        story.append(styled_table(rows, [6*cm, 4*cm, 5*cm]))
    story.append(Paragraph("Recomendaciones de seguimiento", styles["PlantHead"]))
    for recommendation in report["recommendations"]:
        story.append(Paragraph("• " + escape(recommendation), styles["PlantBody"]))
    story.append(Paragraph(
        "Nota metodológica: este resultado es una asistencia visual preliminar. "
        "La confirmación requiere inspección de campo y criterio de un profesional agronómico.",
        styles["PlantBody"]
    ))


# =========================================================
# GRÁFICOS PARA INTERFAZ Y PDF
# =========================================================
def make_class_chart(counts, title="Detecciones por clase"):
    labels = [name.capitalize() for name in CLASS_NAMES]
    values = [counts.get(name, 0) for name in CLASS_NAMES]
    bar_colors = [CLASS_COLORS[name] for name in CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(labels, values, color=bar_colors, width=0.58)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Regiones detectadas")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.20)
    ax.set_axisbelow(True)
    ax.bar_label(bars, padding=4, fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(values + [1]) * 1.18)
    fig.tight_layout()
    return fig


def make_pie_chart(counts):
    present = [name for name in CLASS_NAMES if counts.get(name, 0) > 0]
    values = [counts[name] for name in present]
    if not values:
        return None

    labels = [name.capitalize() for name in present]
    pie_colors = [CLASS_COLORS[name] for name in present]
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, autopct="%1.1f%%", startangle=90,
        colors=pie_colors, pctdistance=0.72,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 9}
    )
    for text in autotexts:
        text.set_fontweight("bold")
        text.set_color("white")
    ax.set_title("Participación por clase", fontsize=13, fontweight="bold", pad=12)
    ax.axis("equal")
    fig.tight_layout()
    return fig


def make_photo_chart(results):
    # Comparación agrupada: cada fotografía muestra una barra por clase.
    photo_labels = [f"Foto {i}" for i in range(1, len(results) + 1)]
    x = list(range(len(results)))
    width = 0.24
    fig_width = max(8, len(results) * 0.7)
    fig, ax = plt.subplots(figsize=(fig_width, 4.2))

    for class_index, class_name in enumerate(CLASS_NAMES):
        values = [item["counts"].get(class_name, 0) for item in results]
        offsets = [position + (class_index - 1) * width for position in x]
        bars = ax.bar(
            offsets, values, width=width, label=class_name.capitalize(),
            color=CLASS_COLORS[class_name]
        )
        ax.bar_label(bars, padding=2, fontsize=7)

    ax.set_title("Hallazgos por fotografía y clase", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Regiones detectadas")
    ax.set_xticks(x)
    ax.set_xticklabels(photo_labels, rotation=35, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.20)
    ax.set_axisbelow(True)
    ax.legend(title="Clase", frameon=False, ncol=3)
    fig.tight_layout()
    return fig

def fig_bytes(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="PNG", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()


def chart_for_pdf(counts, results=None):
    items = [fig_bytes(make_class_chart(counts))]
    pie = make_pie_chart(counts)
    if pie is not None:
        items.append(fig_bytes(pie))
    if results is not None and len(results) > 1:
        items.append(fig_bytes(make_photo_chart(results)))
    return items


# =========================================================
# PDF INDIVIDUAL Y CONSOLIDADO
# =========================================================
def pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="PlantTitle", parent=styles["Title"], fontSize=23,
        leading=28, textColor=colors.HexColor(GREEN), alignment=TA_CENTER,
        spaceAfter=7
    ))
    styles.add(ParagraphStyle(
        name="PlantSub", parent=styles["Normal"], fontSize=9,
        leading=13, textColor=colors.HexColor("#52685a"),
        alignment=TA_CENTER, spaceAfter=14
    ))
    styles.add(ParagraphStyle(
        name="PlantHead", parent=styles["Heading2"], fontSize=13,
        leading=17, textColor=colors.HexColor(GREEN), spaceBefore=10,
        spaceAfter=7
    ))
    styles.add(ParagraphStyle(
        name="PlantBody", parent=styles["BodyText"], fontSize=8.7,
        leading=13, spaceAfter=6
    ))
    return styles


def styled_table(data, widths):
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(GREEN)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#cbdccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f8f3")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def add_branding(story, styles, subtitle):
    story.append(Paragraph("PlantAI", styles["PlantTitle"]))
    story.append(Paragraph(escape(subtitle), styles["PlantSub"]))


def add_technical_scope(story, styles):
    text = (
        "PlantAI utiliza visión artificial para localizar regiones visuales "
        "y asignarlas a las clases disponibles del modelo: roya, coco y minador. "
        "Los resultados apoyan la revisión de muestras y el seguimiento visual "
        "del cultivo. La interpretación depende de la calidad de la imagen, "
        "la iluminación y las características visibles de la hoja."
    )
    story.append(Paragraph("Alcance del análisis", styles["PlantHead"]))
    story.append(Paragraph(text, styles["PlantBody"]))
    story.append(Paragraph(
        "Las cantidades representan regiones detectadas por el modelo; no equivalen "
        "necesariamente a lesiones independientes ni a porcentajes de hojas afectadas.",
        styles["PlantBody"]
    ))


def build_individual_pdf(item):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.5*cm,
                            leftMargin=1.5*cm, topMargin=1.5*cm,
                            bottomMargin=1.5*cm)
    styles = pdf_styles()
    story = []
    add_branding(story, styles, "Informe individual de análisis de hoja de café")
    story.append(Paragraph(
        f"<b>Archivo:</b> {escape(item['filename'])}<br/>"
        f"<b>Fecha:</b> {escape(item['date'])}<br/>"
        f"<b>Modelo:</b> YOLOv8n &nbsp;&nbsp; <b>Umbral:</b> {item['confidence']:.0%}<br/>"
        f"<b>Resolución:</b> {item['width']} × {item['height']} px",
        styles["PlantBody"]
    ))
    story.append(Paragraph("Resumen de resultados", styles["PlantHead"]))
    estado = "Sin afectaciones detectadas" if item["total"] == 0 else "Con regiones asociadas a las clases entrenadas"
    story.append(Paragraph(
        f"Se procesó una fotografía y se obtuvieron <b>{item['total']}</b> "
        f"regiones detectadas por encima del umbral configurado. <b>Resultado:</b> {estado}.", styles["PlantBody"]
    ))
    add_technical_interpretation_pdf(story, styles, item)
    rows = [["Clase", "Detecciones"]]
    for name in CLASS_NAMES:
        rows.append([name.capitalize(), str(item["counts"].get(name, 0))])
    story.append(styled_table(rows, [10*cm, 5*cm]))
    story.append(Paragraph("Evidencia visual", styles["PlantHead"]))
    original = PDFImage(BytesIO(item["original"]), width=7.2*cm, height=8.5*cm, kind="proportional")
    annotated = PDFImage(BytesIO(item["annotated"]), width=7.2*cm, height=8.5*cm, kind="proportional")
    story.append(Table([
        [Paragraph("<b>Original</b>", styles["PlantBody"]), Paragraph("<b>Analizada</b>", styles["PlantBody"])],
        [original, annotated]
    ], colWidths=[8*cm, 8*cm], style=TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), .4, colors.HexColor("#cbdccc")),
        ("INNERGRID", (0, 0), (-1, -1), .3, colors.HexColor("#cbdccc")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ])))
    story.append(Paragraph("Detalle de detecciones", styles["PlantHead"]))
    det_rows = [["N.º", "Clase", "Confianza del modelo"]]
    for idx, detection in enumerate(item["detections"], 1):
        det_rows.append([str(idx), detection["class"].capitalize(), f"{detection['confidence']:.2%}"])
    if len(det_rows) == 1:
        det_rows.append(["—", "Sin detecciones", "—"])
    story.append(styled_table(det_rows, [2*cm, 7*cm, 6*cm]))
    add_technical_scope(story, styles)
    story.append(Paragraph("PlantAI | Prototipo académico | SEP129 - Inteligencia Artificial", styles["PlantSub"]))
    doc.build(story)
    return buffer.getvalue()


def build_consolidated_pdf(results, confidence):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.5*cm,
                            leftMargin=1.5*cm, topMargin=1.5*cm,
                            bottomMargin=1.5*cm)
    styles = pdf_styles()
    story = []
    counts = aggregate_counts(results)
    total = sum(item["total"] for item in results)
    add_branding(story, styles, "Informe consolidado de análisis múltiple de café")
    story.append(Paragraph(
        f"<b>Fecha del informe:</b> {datetime.now().strftime('%d/%m/%Y %H:%M')}<br/>"
        f"<b>Fotografías procesadas:</b> {len(results)}<br/>"
        f"<b>Modelo:</b> YOLOv8n &nbsp;&nbsp; <b>Umbral:</b> {confidence:.0%}<br/>"
        f"<b>Total de regiones detectadas:</b> {total}<br/>"
        f"<b>Fotografías sin afectaciones detectadas:</b> {sum(1 for item in results if item['total'] == 0)}", styles["PlantBody"]
    ))
    story.append(Paragraph("1. Resumen consolidado", styles["PlantHead"]))
    class_rows = [["Clase", "Total de detecciones", "Participación"]]
    for name in CLASS_NAMES:
        count = counts.get(name, 0)
        share = (count / total * 100) if total else 0
        class_rows.append([name.capitalize(), str(count), f"{share:.1f}%"])
    story.append(styled_table(class_rows, [6*cm, 5*cm, 4*cm]))
    story.append(Paragraph("2. Interpretación técnica y recomendaciones", styles["PlantHead"]))
    no_detection = sum(1 for item in results if item["total"] == 0)
    detected_photos = len(results) - no_detection
    story.append(Paragraph(
        f"En {detected_photos} de {len(results)} fotografías se localizaron regiones de las clases entrenadas; "
        f"en {no_detection} no hubo detecciones por encima del umbral. Estos datos describen las salidas "
        "del modelo en la muestra procesada y no constituyen una estimación de incidencia o severidad del lote.",
        styles["PlantBody"]
    ))
    consolidated_recommendations = [
        "Verificar en campo las hojas con detecciones y contrastar los rasgos con referencias fitosanitarias confiables.",
        "Revisar ambas caras de las hojas; para minador, comprobar galerías visibles y su posible actividad reciente.",
        "Para la etiqueta coco, validar el significado de la clase con la guía de anotación del conjunto de datos antes de formular acciones específicas.",
        "Ampliar el muestreo con fotografías de varias plantas y sectores del lote; documentar fecha, ubicación y condiciones de captura.",
        "No inferir porcentaje de plantas afectadas ni severidad a partir del número de cajas detectadas; tampoco aplicar tratamientos únicamente por la predicción del modelo."
    ]
    for recommendation in consolidated_recommendations:
        story.append(Paragraph("• " + escape(recommendation), styles["PlantBody"]))
    story.append(Paragraph("3. Indicadores gráficos", styles["PlantHead"]))
    for chart in chart_for_pdf(counts, results):
        story.append(PDFImage(BytesIO(chart), width=15.5*cm, height=7.5*cm, kind="proportional"))
        story.append(Spacer(1, 6))
    story.append(Paragraph("4. Comparación por fotografía", styles["PlantHead"]))
    photo_rows = [["Fotografía", "Estado", "Detecciones", "Roya", "Coco", "Minador"]]
    for idx, item in enumerate(results, 1):
        photo_rows.append([
            escape(item["filename"][:25]),
            "Sin detecciones" if item["total"] == 0 else "Con hallazgos",
            str(item["total"]),
            str(item["counts"].get("roya", 0)),
            str(item["counts"].get("coco", 0)),
            str(item["counts"].get("minador", 0)),
        ])
    story.append(styled_table(photo_rows, [4.8*cm, 3.0*cm, 2.0*cm, 1.8*cm, 1.8*cm, 1.8*cm]))
    story.append(Paragraph("5. Evidencia individual", styles["PlantHead"]))
    for idx, item in enumerate(results, 1):
        story.append(Paragraph(
            f"<b>Fotografía {idx}: {escape(item['filename'])}</b> — "
            f"{item['total']} regiones detectadas", styles["PlantBody"]
        ))
        orig = PDFImage(BytesIO(item["original"]), width=6.4*cm, height=6.8*cm, kind="proportional")
        ann = PDFImage(BytesIO(item["annotated"]), width=6.4*cm, height=6.8*cm, kind="proportional")
        story.append(Table([[orig, ann]], colWidths=[7.8*cm, 7.8*cm], style=TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOX", (0, 0), (-1, -1), .3, colors.HexColor("#cbdccc")),
            ("INNERGRID", (0, 0), (-1, -1), .3, colors.HexColor("#cbdccc")),
            ("PADDING", (0, 0), (-1, -1), 4),
        ])))
        if idx < len(results):
            story.append(Spacer(1, 9))
    add_technical_scope(story, styles)
    story.append(Paragraph("PlantAI | Prototipo académico | SEP129 - Inteligencia Artificial", styles["PlantSub"]))
    doc.build(story)
    return buffer.getvalue()


def build_individual_reports_zip(results):
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for idx, item in enumerate(results, 1):
            safe_stem = Path(item["filename"]).stem.replace(" ", "_")[:45]
            archive.writestr(
                f"Informe_{idx:02d}_{safe_stem}.pdf",
                build_individual_pdf(item)
            )
    return buffer.getvalue()


# =========================================================
# BARRA LATERAL Y ALCANCE DEL CULTIVO
# =========================================================
with st.sidebar:
    # Tarjeta de identidad visual inspirada en la referencia compartida.
    logo_encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii") if LOGO_PATH.exists() else ""
    logo_html = (f'<img class="sidebar-brand-logo" src="data:image/png;base64,{logo_encoded}" alt="PlantAI">'
                 if logo_encoded else '<div class="sidebar-brand-name">PlantAI</div>')
    st.markdown(f"""
    <div class="sidebar-top-wave"></div>
    <div class="sidebar-brand-card">
      <div class="sidebar-brand-row">{logo_html}</div>
      <div class="sidebar-brand-subtitle">Inteligencia agrícola</div>
      <div class="sidebar-brand-rule"></div>
      <div class="sidebar-brand-foot"><span>✦ &nbsp; Agricultura de<br/> &nbsp;&nbsp;&nbsp; precisión</span><span class="sidebar-brand-live">● En línea</span></div>
    </div>
    <div class="sidebar-section-label"><span class="side-heading-icon">☷</span> Menú principal</div>
    """, unsafe_allow_html=True)
    page = st.radio("Secciones", ["Panel de análisis", "Visión general del modelo", "Informes de resultados"], label_visibility="collapsed", key="plantai_page", format_func=lambda x: {"Panel de análisis":"⌂   Panel de análisis", "Visión general del modelo":"◇   Visión general del modelo", "Informes de resultados":"▤   Informes de resultados"}[x])
    st.markdown("""<div style="height:20px"></div><div class="sidebar-section-label"><span class="side-heading-icon">⚙</span> Configuración del análisis</div>""", unsafe_allow_html=True)
    cultivo = st.selectbox("Cultivo en evaluación", ["Café", "Plátano"], label_visibility="visible")
    st.markdown("<div style='font-size:10px;color:#a9c9b1;margin-top:-7px'>Selecciona el cultivo que deseas evaluar</div>", unsafe_allow_html=True)
    st.markdown("""<div style="height:17px"></div><div class="sidebar-section-label"><span class="side-heading-icon">▣</span> Modelo activo</div><div class="sidebar-model-card"><div class="sidebar-model-top"><span style="font-size:22px;font-weight:850;color:#fff">YOLOv8n</span><span class="sidebar-model-status">ACTIVO</span></div><div style="font-size:12px;color:#d5e6d7;margin-top:5px">Detección de objetos · Cultivo de café</div><div class="sidebar-class-pills"><span class="sidebar-class-pill roya">Roya</span><span class="sidebar-class-pill coco">Coco</span><span class="sidebar-class-pill minador">Minador</span></div><div style="font-size:10px;color:#b7d1bf;margin-top:11px">3 clases entrenadas</div></div>""", unsafe_allow_html=True)
    st.markdown("""<div class="sidebar-section-label" style="margin-top:19px"><span class="side-heading-icon">✦</span> Alcance del proyecto</div><div class="sidebar-caption">El módulo operativo actual corresponde al cultivo de café. El módulo de plátano está previsto para una fase posterior.</div>""", unsafe_allow_html=True)
    st.divider()
    st.markdown("""<div style="font-size:11px;color:#c9ddcf;line-height:1.8">SEP129 · Inteligencia Artificial<br/>Prototipo académico PlantAI</div><div class="sidebar-footer-photo" style="background-image:linear-gradient(180deg,#06351f 0%,rgba(6,53,31,.06) 34%,rgba(6,53,31,.02) 100%),url(data:image/jpeg;base64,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);"></div>""", unsafe_allow_html=True)

if cultivo == "Plátano":
    st.markdown("## 🍃 Módulo de plátano")
    st.info("Este módulo se encuentra previsto para una fase posterior del proyecto.")
    st.warning("Actualmente no existe un modelo entrenado y validado de PlantAI para detectar afectaciones en hojas de plátano.")
    st.stop()

# Encabezado visual principal: banner gráfico local de PlantAI
if BANNER_PATH.exists():
    banner_encoded = base64.b64encode(BANNER_PATH.read_bytes()).decode("ascii")
    st.markdown(
        f'<div class="plantai-banner-image"><img src="data:image/jpeg;base64,{banner_encoded}" alt="PlantAI - Inteligencia artificial aplicada al café"></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown("""
    <div class="plantai-topline"><span>PLATAFORMA DE AGRICULTURA INTELIGENTE</span><span class="plantai-status"><span class="plantai-dot"></span> Módulo de café disponible</span></div>
    <div class="plantai-hero"><div class="hero-copy"><div class="plantai-kicker">Visión artificial · Agricultura de precisión</div><div class="plantai-heading">PlantAI<span style="color:#c4df7c">.</span></div><p class="plantai-description">Tecnología inteligente para el análisis visual de hojas de café. Identifica regiones asociadas con roya, coco y minador mediante nuestro modelo de visión artificial.</p></div><div class="hero-aside"><div class="hero-aside-label">Modelo de detección</div><div class="hero-aside-value">YOLOv8n</div><div class="hero-aside-note">3 clases de análisis · Café</div></div></div>
    """, unsafe_allow_html=True)

if page == "Visión general del modelo":
    st.markdown("<div class='section-intro'><div class='section-eyebrow'>INFORMACIÓN TÉCNICA</div><div class='section-heading'>Visión general del modelo</div><div class='section-caption'>Características y alcance del sistema de detección implementado en PlantAI.</div></div>", unsafe_allow_html=True)
    a,b,c=st.columns(3)
    a.metric("Arquitectura", "YOLOv8n")
    b.metric("Clases entrenadas", "3")
    c.metric("Cultivo operativo", "Café")
    st.markdown("### ¿Qué identifica PlantAI?")
    x1,x2,x3=st.columns(3)
    with x1:
        with st.container(border=True):
            st.markdown("<div style='font-size:30px'>🔴</div><div class='plantai-panel-title'>Roya</div><div class='plantai-panel-sub'>Regiones visuales asociadas con roya del cafeto.</div>",unsafe_allow_html=True)
    with x2:
        with st.container(border=True):
            st.markdown("<div style='font-size:30px'>🟠</div><div class='plantai-panel-title'>Coco</div><div class='plantai-panel-sub'>Regiones visuales clasificadas por el modelo como coco.</div>",unsafe_allow_html=True)
    with x3:
        with st.container(border=True):
            st.markdown("<div style='font-size:30px'>🟢</div><div class='plantai-panel-title'>Minador</div><div class='plantai-panel-sub'>Regiones visuales asociadas con minador.</div>",unsafe_allow_html=True)
    st.markdown("### Alcance y consideraciones")
    st.info("El sistema analiza fotografías de hojas de café y localiza regiones que corresponden a las tres clases con las que fue entrenado. Las puntuaciones de confianza son valores del modelo y no probabilidades de enfermedad.")
    st.warning("Una fotografía sin detecciones se registra como ‘sin afectaciones detectadas’; esto no equivale a certificar que la hoja esté sana. El módulo de plátano aún no está entrenado ni validado.")
    st.stop()

if page == "Informes de resultados":
    st.markdown("<div class='section-intro'><div class='section-eyebrow'>HISTORIAL DE ESTA SESIÓN</div><div class='section-heading'>Informes de resultados</div><div class='section-caption'>Consulta y descarga los resultados generados durante la sesión actual de PlantAI.</div></div>", unsafe_allow_html=True)
    single_saved=st.session_state.get("plantai_single_result")
    batch_saved=st.session_state.get("plantai_batch_results", [])
    if not single_saved and not batch_saved:
        st.info("Todavía no hay informes en esta sesión. Ingresa al Panel de análisis, carga fotografías y ejecuta una evaluación para generar resultados.")
    if single_saved:
        st.markdown("### Último análisis individual")
        st.write(f"**Archivo:** {single_saved['filename']} · **Regiones detectadas:** {single_saved['total']}")
        st.download_button("Descargar informe individual PDF", build_individual_pdf(single_saved), file_name=f"PlantAI_{Path(single_saved['filename']).stem}.pdf", mime="application/pdf", use_container_width=True)
    if batch_saved:
        st.markdown("### Último análisis múltiple")
        no_det=sum(1 for item in batch_saved if item['total']==0)
        r1,r2,r3=st.columns(3)
        r1.metric("Fotografías procesadas",len(batch_saved))
        r2.metric("Regiones detectadas",sum(item['total'] for item in batch_saved))
        r3.metric("Sin afectaciones detectadas",no_det)
        p1,p2=st.columns(2)
        with p1:
            st.download_button("Descargar informe consolidado PDF",build_consolidated_pdf(batch_saved,batch_saved[0]['confidence']),file_name="PlantAI_Informe_Consolidado.pdf",mime="application/pdf",use_container_width=True)
        with p2:
            st.download_button("Descargar informes individuales ZIP",build_individual_reports_zip(batch_saved),file_name="PlantAI_Informes_Individuales.zip",mime="application/zip",use_container_width=True)
        with st.expander("Ver fotografías procesadas"):
            for i,item in enumerate(batch_saved,1):
                st.write(f"{i}. {item['filename']} — {'Sin afectaciones detectadas' if item['total']==0 else str(item['total'])+' regiones detectadas'}")
    st.caption("Los informes se conservan en la memoria de la sesión activa. Al reiniciar la aplicación, este historial temporal puede reiniciarse.")
    st.stop()

# =========================================================
# CONFIGURACIÓN Y MODO DE ANÁLISIS
# =========================================================
st.markdown("<div class='section-intro'><div class='section-eyebrow'>CENTRO DE ANÁLISIS</div><div class='section-heading'>Análisis de hojas de café</div><div class='section-caption'>Selecciona una modalidad y configura los parámetros para iniciar la evaluación visual.</div></div>", unsafe_allow_html=True)
mode = st.radio(
    "Modalidad de análisis",
    ["Análisis individual", "Análisis múltiple"],
    horizontal=True,
    help="El análisis múltiple procesa las fotografías una por una para optimizar el uso de memoria de la GPU.",
)

cfg1, cfg2 = st.columns(2)
with cfg1:
    confidence = st.slider("Umbral de confianza", 0.10, 0.90, 0.35, 0.05,
                           help="Umbral mínimo para mostrar una predicción.")
with cfg2:
    image_width = st.slider("Tamaño de visualización", 250, 800, 500, 50,
                            help="Solo cambia el tamaño mostrado en pantalla, no la resolución de análisis.")
st.caption("Las puntuaciones de confianza son valores del modelo; no representan probabilidades de enfermedad.")
st.divider()


# =========================================================
# ANÁLISIS INDIVIDUAL
# =========================================================
if mode == "Análisis individual":
    with st.container(border=True):
        st.markdown("<div class='plantai-panel-title'>📷 Evaluación de una fotografía</div><div class='plantai-panel-sub'>Carga una imagen clara de una hoja de café para analizarla con el modelo.</div>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
        "Selecciona una fotografía de una hoja de café",
        type=["jpg", "jpeg", "png"], key="single_upload"
    )
    if uploaded:
        preview = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Fotografía seleccionada")
            st.image(preview, width=image_width)
        with c2:
            st.markdown("#### Información de la imagen")
            st.metric("Ancho", f"{preview.width} px")
            st.metric("Alto", f"{preview.height} px")
            st.metric("Umbral", f"{confidence:.0%}")
        if st.button("🔍 Analizar fotografía", type="primary", use_container_width=True):
            try:
                with st.spinner("PlantAI está analizando la fotografía..."):
                    model = load_coffee_model()
                    device = 0 if torch.cuda.is_available() else "cpu"
                    st.session_state["plantai_single_result"] = analyze_one(model, uploaded, confidence, device)
                    st.session_state["plantai_single_key"] = (uploaded.name, confidence)
                st.success("Análisis individual completado.")
            except Exception as error:
                st.error(f"No fue posible analizar la fotografía: {error}")

    single_result = st.session_state.get("plantai_single_result")
    if single_result:
        current_key = (uploaded.name, confidence) if uploaded else None
        saved_key = st.session_state.get("plantai_single_key")
        if current_key != saved_key:
            st.info("La selección o el umbral cambió. Ejecuta nuevamente el análisis para actualizar los resultados.")
        else:
            st.divider()
            st.markdown("## 📊 Resultados del análisis")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Regiones detectadas", single_result["total"])
            m2.metric("Clases identificadas", len(single_result["counts"]))
            m3.metric("Resultado de la hoja", "Sin detecciones" if single_result["total"] == 0 else "Con hallazgos")
            m4.metric("Umbral utilizado", f"{single_result['confidence']:.0%}")
            left, right = st.columns(2)
            with left:
                st.markdown("#### Imagen original")
                st.image(Image.open(BytesIO(single_result["original"])), width=image_width)
            with right:
                st.markdown("#### Imagen analizada")
                st.image(Image.open(BytesIO(single_result["annotated"])), width=image_width)
            st.markdown("### Hallazgos por clase")
            class_cols = st.columns(3)
            for col, class_name in zip(class_cols, CLASS_NAMES):
                col.metric(class_name.capitalize(), single_result["counts"].get(class_name, 0))
            with st.expander("Consultar detalle de detecciones"):
                if single_result["detections"]:
                    for idx, det in enumerate(single_result["detections"], 1):
                        st.write(f"**Detección {idx}:** {det['class'].capitalize()} — Confianza: {det['confidence']:.2%}")
                else:
                    st.write("No se registraron detecciones por encima del umbral seleccionado.")
            st.markdown("### Distribución de detecciones")
            st.pyplot(make_class_chart(single_result["counts"]), use_container_width=True)
            report = technical_interpretation(single_result)
            st.markdown("### Informe técnico fitosanitario preliminar")
            with st.container(border=True):
                st.markdown(f"**Estado de revisión:** {report['review_level']}")
                st.write(report["interpretation"])
                if report["class_details"]:
                    st.markdown("**Detalle por clase detectada**")
                    detail_cols = st.columns(len(report["class_details"]))
                    for col, detail in zip(detail_cols, report["class_details"]):
                        col.metric(detail["class"].capitalize(), detail["count"], f"Confianza media: {detail['mean_confidence']:.1%}")
                st.markdown("**Recomendaciones de seguimiento**")
                for recommendation in report["recommendations"]:
                    st.markdown(f"- {recommendation}")
                st.caption("Alcance: orientación preliminar basada en detección visual. La confirmación requiere inspección en campo; no usar esta salida como única base para aplicar tratamientos.")
            pdf = build_individual_pdf(single_result)
            st.download_button("📥 Descargar informe individual PDF", pdf,
                               file_name=f"PlantAI_Informe_{Path(single_result['filename']).stem}.pdf",
                               mime="application/pdf", use_container_width=True)


# =========================================================
# ANÁLISIS MÚLTIPLE
# =========================================================
else:
    with st.container(border=True):
        st.markdown("<div class='plantai-panel-title'>📷 Evaluación de varias fotografías</div><div class='plantai-panel-sub'>Puedes cargar hasta 20 imágenes JPG, JPEG o PNG. PlantAI las procesará una por una para optimizar la memoria de la GPU.</div>", unsafe_allow_html=True)
        uploads = st.file_uploader(
        "Selecciona varias fotografías de hojas de café",
        type=["jpg", "jpeg", "png"], accept_multiple_files=True,
        key="multiple_upload"
    )
    if uploads:
        if len(uploads) > MAX_IMAGES:
            st.error(f"Seleccionaste {len(uploads)} fotografías. El máximo por sesión es {MAX_IMAGES}.")
        else:
            st.success(f"{len(uploads)} fotografía(s) seleccionada(s).")
            with st.expander("Ver fotografías seleccionadas", expanded=False):
                preview_cols = st.columns(4)
                for idx, uploaded in enumerate(uploads):
                    with preview_cols[idx % 4]:
                        try:
                            preview = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
                            st.image(preview, use_container_width=True)
                            st.caption(uploaded.name)
                        except Exception:
                            st.warning(f"No se pudo previsualizar: {uploaded.name}")
            if st.button("🚀 Analizar todas las fotografías", type="primary", use_container_width=True):
                try:
                    model = load_coffee_model()
                    device = 0 if torch.cuda.is_available() else "cpu"
                    results = []
                    progress = st.progress(0, text="Preparando análisis...")
                    status = st.empty()
                    for idx, uploaded in enumerate(uploads, 1):
                        status.write(f"Procesando fotografía {idx} de {len(uploads)}: {uploaded.name}")
                        try:
                            item = analyze_one(model, uploaded, confidence, device)
                            results.append(item)
                        except Exception as image_error:
                            st.warning(f"No se pudo procesar {uploaded.name}: {image_error}")
                        progress.progress(idx / len(uploads), text=f"Procesadas {idx} de {len(uploads)}")
                    if results:
                        st.session_state["plantai_batch_results"] = results
                        st.session_state["plantai_batch_key"] = (tuple((u.name, len(u.getvalue())) for u in uploads), confidence)
                        st.success(f"Proceso terminado. Se analizaron {len(results)} de {len(uploads)} fotografías.")
                    else:
                        st.error("No fue posible analizar ninguna fotografía.")
                    status.empty()
                except Exception as error:
                    st.error(f"No fue posible completar el análisis múltiple: {error}")

    batch_results = st.session_state.get("plantai_batch_results", [])
    if batch_results:
        current_batch_key = (tuple((u.name, len(u.getvalue())) for u in uploads), confidence) if uploads else None
        saved_batch_key = st.session_state.get("plantai_batch_key")
        if current_batch_key != saved_batch_key:
            st.info("La selección de fotografías o el umbral cambió. Ejecuta nuevamente el análisis para actualizar los resultados.")
        else:
            combined = aggregate_counts(batch_results)
            total_detections = sum(item["total"] for item in batch_results)
            st.divider()
            st.markdown("## 📊 Resultados del análisis múltiple")
            no_detection_images = sum(1 for item in batch_results if item["total"] == 0)
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Fotografías procesadas", len(batch_results))
            m2.metric("Regiones detectadas", total_detections)
            m3.metric("Clases identificadas", sum(1 for name in CLASS_NAMES if combined.get(name, 0) > 0))
            m4.metric("Sin afectaciones detectadas", no_detection_images)
            m5.metric("Umbral utilizado", f"{confidence:.0%}")
            st.markdown("### Distribución de detecciones por clase")
            chart1, chart2 = st.columns(2)
            with chart1:
                st.pyplot(make_class_chart(combined), use_container_width=True)
            with chart2:
                pie_fig = make_pie_chart(combined)
                if pie_fig is not None:
                    st.pyplot(pie_fig, use_container_width=True)
                else:
                    st.info("No se registraron detecciones para construir el gráfico circular.")
            st.markdown("### Comparación entre fotografías")
            st.pyplot(make_photo_chart(batch_results), use_container_width=True)
            st.markdown("### Resultados individuales")
            st.caption("Las fotografías sin detecciones se contabilizan aparte. Esto indica que el modelo no encontró las tres clases entrenadas por encima del umbral; no certifica que la hoja esté sana.")
            for idx, item in enumerate(batch_results, 1):
                estado = "Sin afectaciones detectadas" if item["total"] == 0 else f"{item['total']} regiones detectadas"
                with st.expander(f"Fotografía {idx}: {item['filename']} — {estado}", expanded=(idx == 1)):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Imagen original**")
                        st.image(Image.open(BytesIO(item["original"])), width=image_width)
                    with c2:
                        st.markdown("**Imagen analizada**")
                        st.image(Image.open(BytesIO(item["annotated"])), width=image_width)
                    counts_cols = st.columns(3)
                    for col, class_name in zip(counts_cols, CLASS_NAMES):
                        col.metric(class_name.capitalize(), item["counts"].get(class_name, 0))
                    if item["total"] == 0:
                        st.success("Sin afectaciones detectadas por el modelo en esta fotografía.")
                    st.caption("Confianza de cada predicción: puntuación del modelo, no probabilidad de enfermedad.")
                    individual_pdf = build_individual_pdf(item)
                    st.download_button(
                        "Descargar PDF individual", individual_pdf,
                        file_name=f"PlantAI_{idx:02d}_{Path(item['filename']).stem}.pdf",
                        mime="application/pdf", key=f"individual_pdf_{idx}_{Path(item['filename']).stem}"
                    )
            st.markdown("### Interpretación técnica del lote")
            batch_detected = len(batch_results) - no_detection_images
            with st.container(border=True):
                st.markdown(f"**Estado de revisión:** {'Revisión de campo recomendada' if total_detections else 'Muestreo complementario'}")
                st.write(
                    f"En {batch_detected} de {len(batch_results)} fotografías se localizaron regiones visuales "
                    f"asociadas con las clases entrenadas. En {no_detection_images} fotografías no hubo "
                    "detecciones por encima del umbral. Este resumen corresponde a la muestra cargada y "
                    "no permite estimar incidencia, prevalencia ni severidad del lote."
                )
                st.markdown("**Recomendaciones técnicas**")
                batch_recommendations = [
                    "Inspeccionar presencialmente las hojas con detecciones y confirmar los rasgos antes de tomar decisiones de manejo.",
                    "Revisar ambas caras de las hojas; para minador, verificar galerías visibles y si corresponden a daño reciente.",
                    "Contrastar la clase coco con la guía de etiquetado del proyecto; no atribuirle una especie o tratamiento sin validación.",
                    "Ampliar el muestreo a diferentes plantas y sectores del lote, registrando fecha, ubicación y condiciones de captura.",
                    "No interpretar el número de regiones como número de lesiones ni aplicar productos fitosanitarios basándose únicamente en la predicción."
                ]
                for recommendation in batch_recommendations:
                    st.markdown(f"- {recommendation}")
                st.caption("Las fotografías sin detecciones no se certifican como sanas. Se recomienda complementar con inspección agronómica.")
            st.divider()
            st.markdown("## 📄 Informes de la sesión")
            col_pdf1, col_pdf2 = st.columns(2)
            with col_pdf1:
                consolidated_pdf = build_consolidated_pdf(batch_results, confidence)
                st.download_button(
                    "📥 Descargar informe consolidado PDF", consolidated_pdf,
                    file_name="PlantAI_Informe_Consolidado.pdf", mime="application/pdf",
                    use_container_width=True
                )
            with col_pdf2:
                individual_zip = build_individual_reports_zip(batch_results)
                st.download_button(
                    "📦 Descargar todos los informes individuales (ZIP)", individual_zip,
                    file_name="PlantAI_Informes_Individuales.zip", mime="application/zip",
                    use_container_width=True
                )
            st.caption("Los gráficos resumen las predicciones generadas en esta sesión. La proporción de clases no representa incidencia, prevalencia ni severidad del cultivo.")


# =========================================================
# PIE DE PÁGINA
# =========================================================
st.divider()
st.markdown(
    "<div style='text-align:center;color:#718174;padding:15px;font-size:13px;'>"
    "🌱 <b>PlantAI</b> | SEP129 - Inteligencia Artificial<br/>"
    "Prototipo académico de análisis de hojas de café mediante visión artificial."
    "</div>", unsafe_allow_html=True
)
