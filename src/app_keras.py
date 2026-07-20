import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

st.set_page_config(
    page_title="Deteksi Sampah",
    page_icon="♻️",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --green: #00C853;
    --red: #FF3D00;
    --blue: #2979FF;
    --dark: #0A0A0A;
    --card: #111111;
    --border: #222222;
    --text: #F0F0F0;
    --muted: #666666;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: var(--dark);
    color: var(--text);
}

.stApp { background-color: var(--dark); }
#MainMenu, footer, header { visibility: hidden; }

.eco-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.eco-header h1 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 3rem;
    letter-spacing: -2px;
    margin: 0;
    background: linear-gradient(135deg, #00C853 0%, #B2FF59 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.eco-header p {
    color: var(--muted);
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    margin-top: 0.5rem;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1.5rem 0 0.8rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
}

.stats-row {
    display: flex;
    gap: 1rem;
    margin: 1.2rem 0;
}
.stat-card {
    flex: 1;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.stat-card.organic  { border-color:#00C853; box-shadow:0 0 20px rgba(0,200,83,0.1); }
.stat-card.inorganic{ border-color:#FF3D00; box-shadow:0 0 20px rgba(255,61,0,0.1); }
.stat-card.total    { border-color:#2979FF; box-shadow:0 0 20px rgba(41,121,255,0.1); }
.stat-number {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.2rem;
    line-height: 1;
}
.stat-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-top: 0.3rem;
}
.organic .stat-number  { color: #00C853; }
.inorganic .stat-number{ color: #FF3D00; }
.total .stat-number    { color: #2979FF; }

/* Table */
.eco-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
    margin-top: 0.5rem;
}
.eco-table th {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    padding: 0.7rem 0.8rem;
    text-align: left;
    border-bottom: 1px solid var(--border);
}
.eco-table td {
    padding: 0.6rem 0.8rem;
    border-bottom: 1px solid #1a1a1a;
    vertical-align: middle;
}
.eco-table tr:hover td {
    background: #161616;
}
.eco-table tr:last-child td {
    border-bottom: none;
}

.badge {
    padding: 0.25rem 0.7rem;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    display: inline-block;
}
.badge-organik   { background:rgba(0,200,83,0.15);  color:#00C853; border:1px solid #00C853; }
.badge-anorganik { background:rgba(255,61,0,0.15);  color:#FF3D00; border:1px solid #FF3D00; }

.conf-bar-bg   { background:var(--border); border-radius:4px; height:5px; width:100px; display:inline-block; vertical-align:middle; }
.conf-bar-fill { height:5px; border-radius:4px; display:block; }

/* Crop image in table */
.crop-thumb {
    width: 52px;
    height: 52px;
    object-fit: cover;
    border-radius: 6px;
    border: 1px solid var(--border);
}

.no-detect {
    text-align:center;
    padding: 3rem;
    color: var(--muted);
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 2px;
}

.placeholder-box {
    height: 380px;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 2px dashed #222;
    border-radius: 12px;
    color: #333;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_models():
    yolo = YOLO("models/YOLOv8m.pt")
    base_model = EfficientNetB0(weights=None, include_top=False, input_shape=(224,224,3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.2)(x)
    output = Dense(2, activation='softmax')(x)
    eff = Model(inputs=base_model.input, outputs=output)
    eff.load_weights("models/best_model.h5")
    eff.trainable = False
    return yolo, eff

CLASS_NAMES = ['anorganik', 'organik']

# HEADER
st.markdown("""
<div class="eco-header">
    <h1>TrashSCAN</h1>
    <p>Sistem Deteksi & Klasifikasi Sampah Organik dan Anorganik</p>
</div>
""", unsafe_allow_html=True)

# SIDEBAR
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Model")
    conf_thresh = st.slider("Confidence Threshold", 0.05, 0.95, 0.15, 0.05)
    iou_thresh  = st.slider("IoU Threshold", 0.1, 0.9, 0.4, 0.05)
    max_det     = st.slider("Maks Deteksi", 10, 300, 100, 10)
    st.markdown("---")
    st.markdown("### 📖 Keterangan")
    st.markdown("""
    <div style='font-size:0.85rem;color:#888;line-height:1.8;'>
    🟢 <b style='color:#00C853'>Organik</b><br>
    Sisa makanan, daun, ranting<br><br>
    🔴 <b style='color:#FF3D00'>Anorganik</b><br>
    Plastik, logam, kaca, kertas
    </div>
    """, unsafe_allow_html=True)

# LAYOUT
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('<div class="section-title">📁 Upload Gambar</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Pilih gambar", type=["jpg","png","jpeg"], label_visibility="collapsed")

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Gambar Input", use_container_width=True)
    else:
        st.markdown("""
        <div class="placeholder-box">
            <div style="text-align:center;">
                <div style="font-size:3rem;">📸</div>
                <div style="font-family:'Space Mono',monospace;font-size:0.75rem;
                            letter-spacing:2px;text-transform:uppercase;margin-top:1rem;color:#444;">
                    Upload gambar untuk memulai
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

with col2:
    if uploaded_file:
        st.markdown('<div class="section-title">🔍 Hasil Analisis</div>', unsafe_allow_html=True)

        with st.spinner("Memproses gambar..."):
            yolo_model, eff_model = load_models()
            img_np  = np.array(image)
            results = yolo_model(img_np, conf=conf_thresh, iou=iou_thresh, max_det=max_det)
            boxes   = results[0].boxes.xyxy.cpu().numpy()

            detections = []
            img_result = img_np.copy()

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                crop = img_np[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                crop_pil = Image.fromarray(crop)
                crop_224 = crop_pil.resize((224, 224))
                crop_arr = np.expand_dims(preprocess_input(np.array(crop_224)), 0)

                pred   = eff_model.predict(crop_arr, verbose=0)
                cls_id = np.argmax(pred[0])
                conf   = float(np.max(pred[0]) * 100)
                label  = CLASS_NAMES[cls_id]

                detections.append({
                    "no"   : i + 1,
                    "label": label,
                    "conf" : conf,
                    "crop" : crop_pil,
                    "box"  : (x1, y1, x2, y2)
                })

                color = (0, 200, 83) if label == 'organik' else (255, 61, 0)
                cv2.rectangle(img_result, (x1,y1), (x2,y2), color, 2)
                text = f"{label} {conf:.0f}%"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(img_result, (x1, max(y1-20,0)), (x1+tw+4, max(y1,20)), color, -1)
                cv2.putText(img_result, text, (x1+2, max(y1-5,15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

        # Stats
        n_total     = len(detections)
        n_organik   = sum(1 for d in detections if d['label'] == 'organik')
        n_anorganik = sum(1 for d in detections if d['label'] == 'anorganik')

        st.markdown(f"""
        <div class="stats-row">
            <div class="stat-card total">
                <div class="stat-number">{n_total}</div>
                <div class="stat-label">Total Objek</div>
            </div>
            <div class="stat-card organic">
                <div class="stat-number">{n_organik}</div>
                <div class="stat-label">Organik</div>
            </div>
            <div class="stat-card inorganic">
                <div class="stat-number">{n_anorganik}</div>
                <div class="stat-label">Anorganik</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if n_total == 0:
            st.warning("Tidak ada objek terdeteksi. Coba turunkan Confidence Threshold di sidebar.")
        else:
            # Hasil gambar
            st.image(img_result, caption="Hasil Deteksi", use_container_width=True)

            # Tabel detail
            st.markdown('<div class="section-title">📋 Detail Objek Terdeteksi</div>', unsafe_allow_html=True)

            # Header tabel
            st.markdown("""
            <table class="eco-table">
                <thead>
                    <tr>
                        <th>#</th>
                        <th>Crop</th>
                        <th>Klasifikasi</th>
                        <th>Confidence</th>
                        <th>Koordinat</th>
                    </tr>
                </thead>
            </table>
            """, unsafe_allow_html=True)

            # Baris tabel dengan crop image
            for d in detections:
                badge_cls  = "badge-organik" if d['label'] == "organik" else "badge-anorganik"
                bar_color  = "#00C853" if d['label'] == "organik" else "#FF3D00"
                x1,y1,x2,y2 = d['box']

                col_no, col_crop, col_label, col_conf, col_coord = st.columns([0.5, 1, 1.5, 2, 2])

                with col_no:
                    st.markdown(f"<div style='padding:0.5rem 0; font-family:Space Mono,monospace; font-size:0.8rem; color:#666;'>#{d['no']:02d}</div>", unsafe_allow_html=True)

                with col_crop:
                    crop_thumb = d['crop'].resize((56, 56))
                    st.image(crop_thumb)

                with col_label:
                    st.markdown(f"<div style='padding:0.6rem 0;'><span class='badge {badge_cls}'>{d['label']}</span></div>", unsafe_allow_html=True)

                with col_conf:
                    st.markdown(f"""
                    <div style='padding:0.5rem 0;'>
                        <div style='font-family:Space Mono,monospace;font-size:0.75rem;color:#aaa;margin-bottom:4px;'>{d['conf']:.1f}%</div>
                        <div class='conf-bar-bg'>
                            <div class='conf-bar-fill' style='width:{min(d['conf'],100)}%;background:{bar_color};'></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_coord:
                    st.markdown(f"<div style='padding:0.5rem 0;font-family:Space Mono,monospace;font-size:0.7rem;color:#555;'>({x1},{y1}) → ({x2},{y2})</div>", unsafe_allow_html=True)

                st.markdown("<hr style='border:none;border-top:1px solid #1a1a1a;margin:0;'>", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="placeholder-box">
            <div style="text-align:center;">
                <div style="font-size:3rem;">📊</div>
                <div style="font-family:'Space Mono',monospace;font-size:0.75rem;
                            letter-spacing:2px;text-transform:uppercase;margin-top:1rem;color:#444;">
                    Hasil akan muncul di sini
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)