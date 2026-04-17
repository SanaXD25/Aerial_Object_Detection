import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import tempfile
import tensorflow as tf
from io import BytesIO
import time
import base64

#page Config 
st.set_page_config(
    page_title="SkyScope — Bird vs Drone AI",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded"
)

#  CSS 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:wght@300;400;600&display=swap');

/* ── Root Theme ── */
:root {
    --sky-dark:    #050d1a;
    --sky-mid:     #0a1628;
    --sky-blue:    #0d2137;
    --accent-cyan: #00d4ff;
    --accent-gold: #ffd700;
    --accent-green:#00ff88;
    --accent-red:  #ff4444;
    --text-main:   #e8f4f8;
    --text-dim:    #8ab4c8;
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
    color: var(--text-main);
}

.stApp {
    background: linear-gradient(180deg, #020810 0%, #050d1a 40%, #0a1a2e 100%);
    min-height: 100vh;
    overflow-x: hidden;
}

/* ── Star field background ── */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; width: 100%; height: 100%;
    background-image:
        radial-gradient(1px 1px at 10% 15%, rgba(255,255,255,0.6) 0%, transparent 100%),
        radial-gradient(1px 1px at 25% 60%, rgba(255,255,255,0.4) 0%, transparent 100%),
        radial-gradient(1px 1px at 40% 30%, rgba(255,255,255,0.7) 0%, transparent 100%),
        radial-gradient(1px 1px at 55% 80%, rgba(255,255,255,0.5) 0%, transparent 100%),
        radial-gradient(1px 1px at 70% 20%, rgba(255,255,255,0.6) 0%, transparent 100%),
        radial-gradient(1px 1px at 85% 55%, rgba(255,255,255,0.4) 0%, transparent 100%),
        radial-gradient(1px 1px at 92% 10%, rgba(255,255,255,0.7) 0%, transparent 100%),
        radial-gradient(1px 1px at 5%  90%, rgba(255,255,255,0.3) 0%, transparent 100%),
        radial-gradient(1px 1px at 60% 45%, rgba(200,220,255,0.5) 0%, transparent 100%),
        radial-gradient(1px 1px at 30% 75%, rgba(200,220,255,0.4) 0%, transparent 100%);
    pointer-events: none;
    z-index: 0;
}

/* ── Animated Bird SVG scene ── */
.sky-scene {
    position: relative;
    width: 100%;
    height: 140px;
    overflow: hidden;
    margin-bottom: 1rem;
}

/* Bird shape using CSS */
.bird {
    position: absolute;
    width: 40px;
    height: 20px;
    top: 40px;
    animation: flyAcross linear infinite;
}

.bird::before, .bird::after {
    content: '';
    position: absolute;
    top: 0;
    width: 20px;
    height: 12px;
    border-top: 3px solid var(--accent-cyan);
    border-radius: 50% 50% 0 0;
    animation: flapWing 0.4s ease-in-out infinite alternate;
}
.bird::before { left: 0; transform-origin: right bottom; }
.bird::after  { right: 0; transform-origin: left bottom; transform: scaleX(-1); }

.bird-1 { animation-duration: 14s; animation-delay: 0s;   top: 35px; }
.bird-2 { animation-duration: 18s; animation-delay: -5s;  top: 55px; width: 30px; }
.bird-2::before, .bird-2::after { width: 15px; height: 9px; border-color: rgba(0,212,255,0.6); animation-duration: 0.35s; }
.bird-3 { animation-duration: 22s; animation-delay: -9s;  top: 25px; width: 25px; }
.bird-3::before, .bird-3::after { width: 12px; height: 7px; border-color: rgba(0,212,255,0.4); animation-duration: 0.3s; }
.bird-4 { animation-duration: 16s; animation-delay: -3s;  top: 70px; width: 35px; }
.bird-4::before, .bird-4::after { width: 17px; height: 10px; border-color: rgba(100,220,255,0.7); animation-duration: 0.38s; }
.bird-5 { animation-duration: 20s; animation-delay: -12s; top: 45px; width: 22px; }
.bird-5::before, .bird-5::after { width: 11px; height: 7px; border-color: rgba(0,212,255,0.5); animation-duration: 0.32s; }

@keyframes flyAcross {
    from { left: -60px; }
    to   { left: 110%;  }
}

@keyframes flapWing {
    from { transform: rotate(-25deg); }
    to   { transform: rotate(15deg);  }
}
.bird::after {
    animation: flapWingRight 0.4s ease-in-out infinite alternate;
}
@keyframes flapWingRight {
    from { transform: scaleX(-1) rotate(-25deg); }
    to   { transform: scaleX(-1) rotate(15deg);  }
}

/* Drone animation */
.drone {
    position: absolute;
    font-size: 28px;
    top: 80px;
    animation: droneFly 25s linear infinite;
    filter: drop-shadow(0 0 8px rgba(255,215,0,0.8));
}
.drone-1 { animation-duration: 25s; animation-delay: -8s;  top: 90px; }
.drone-2 { animation-duration: 32s; animation-delay: -20s; top: 60px; font-size: 20px; }

@keyframes droneFly {
    0%   { left: 110%; opacity: 0; }
    5%   { opacity: 1; }
    95%  { opacity: 1; }
    100% { left: -80px; opacity: 0; }
}

/* ── Header ── */
.hero-title {
    font-family: 'Orbitron', monospace;
    font-size: 3rem;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(135deg, #00d4ff 0%, #ffffff 50%, #ffd700 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: 0.15em;
    text-shadow: none;
    margin: 0;
    line-height: 1.1;
}

.hero-sub {
    font-family: 'Exo 2', sans-serif;
    text-align: center;
    color: var(--text-dim);
    font-size: 1rem;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-top: 0.5rem;
    margin-bottom: 0;
}

.header-divider {
    width: 80%;
    height: 1px;
    background: linear-gradient(90deg, transparent, #00d4ff, transparent);
    margin: 1.5rem auto;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #060e1c 0%, #0a1628 100%);
    border-right: 1px solid rgba(0, 212, 255, 0.2);
}

section[data-testid="stSidebar"] * {
    color: var(--text-main) !important;
}

.sidebar-label {
    font-family: 'Orbitron', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: var(--accent-cyan) !important;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}

/* ── Upload Area ── */
[data-testid="stFileUploader"] {
    background: rgba(0, 212, 255, 0.04);
    border: 2px dashed rgba(0, 212, 255, 0.3);
    border-radius: 12px;
    padding: 1rem;
    transition: all 0.3s;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(0, 212, 255, 0.7);
    background: rgba(0, 212, 255, 0.08);
}

/* ── Buttons ── */
.stButton > button {
    font-family: 'Orbitron', monospace !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.15em !important;
    font-weight: 700 !important;
    width: 100%;
    padding: 0.75rem 1rem !important;
    border-radius: 8px !important;
    border: none !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    text-transform: uppercase !important;
}

.stButton:first-of-type > button {
    background: linear-gradient(135deg, #00d4ff, #0087cc) !important;
    color: #020810 !important;
    box-shadow: 0 0 20px rgba(0, 212, 255, 0.4) !important;
}
.stButton:first-of-type > button:hover {
    box-shadow: 0 0 35px rgba(0, 212, 255, 0.7) !important;
    transform: translateY(-1px) !important;
}

.stButton:last-of-type > button {
    background: linear-gradient(135deg, #ffd700, #cc9900) !important;
    color: #020810 !important;
    box-shadow: 0 0 20px rgba(255, 215, 0, 0.4) !important;
}
.stButton:last-of-type > button:hover {
    box-shadow: 0 0 35px rgba(255, 215, 0, 0.7) !important;
    transform: translateY(-1px) !important;
}

/* ── Cards ── */
.result-card {
    background: rgba(10, 22, 40, 0.8);
    border: 1px solid rgba(0, 212, 255, 0.2);
    border-radius: 16px;
    padding: 1.5rem;
    backdrop-filter: blur(10px);
    margin-bottom: 1rem;
}

.prediction-bird {
    border-color: rgba(0, 255, 136, 0.5);
    box-shadow: 0 0 25px rgba(0, 255, 136, 0.15);
}

.prediction-drone {
    border-color: rgba(255, 68, 68, 0.5);
    box-shadow: 0 0 25px rgba(255, 68, 68, 0.15);
}

/* ── Confidence bar ── */
.conf-bar-outer {
    background: rgba(255,255,255,0.08);
    border-radius: 50px;
    height: 14px;
    width: 100%;
    overflow: hidden;
    margin: 0.5rem 0;
}
.conf-bar-inner-bird {
    height: 100%;
    border-radius: 50px;
    background: linear-gradient(90deg, #00ff88, #00cc66);
    box-shadow: 0 0 10px rgba(0,255,136,0.6);
    transition: width 0.8s ease;
}
.conf-bar-inner-drone {
    height: 100%;
    border-radius: 50px;
    background: linear-gradient(90deg, #ff4444, #cc0000);
    box-shadow: 0 0 10px rgba(255,68,68,0.6);
    transition: width 0.8s ease;
}

/* ── Prediction badge ── */
.pred-badge {
    display: inline-block;
    font-family: 'Orbitron', monospace;
    font-size: 2rem;
    font-weight: 900;
    padding: 0.5rem 1.5rem;
    border-radius: 10px;
    margin-bottom: 0.5rem;
}
.pred-badge-bird {
    background: rgba(0,255,136,0.15);
    color: #00ff88;
    border: 2px solid rgba(0,255,136,0.5);
    text-shadow: 0 0 20px rgba(0,255,136,0.8);
}
.pred-badge-drone {
    background: rgba(255,68,68,0.15);
    color: #ff4444;
    border: 2px solid rgba(255,68,68,0.5);
    text-shadow: 0 0 20px rgba(255,68,68,0.8);
}

/* ── Stats row ── */
.stat-box {
    background: rgba(0,212,255,0.06);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 10px;
    padding: 0.8rem;
    text-align: center;
}
.stat-value {
    font-family: 'Orbitron', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--accent-cyan);
}
.stat-label {
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    color: var(--text-dim);
    text-transform: uppercase;
}

/* ── Section title ── */
.section-title {
    font-family: 'Orbitron', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.25em;
    color: var(--accent-cyan);
    text-transform: uppercase;
    border-bottom: 1px solid rgba(0,212,255,0.2);
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}

/* ── Streamlit elements cleanup ── */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid rgba(0,212,255,0.15);
}

div[data-testid="stMarkdownContainer"] p {
    color: var(--text-main);
}

.stDownloadButton > button {
    font-family: 'Orbitron', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.1em !important;
    background: rgba(0,212,255,0.1) !important;
    color: var(--accent-cyan) !important;
    border: 1px solid rgba(0,212,255,0.4) !important;
    border-radius: 8px !important;
    width: 100% !important;
    transition: all 0.3s !important;
}
.stDownloadButton > button:hover {
    background: rgba(0,212,255,0.2) !important;
    box-shadow: 0 0 15px rgba(0,212,255,0.4) !important;
}

/* Spinner */
.stSpinner > div {
    border-top-color: var(--accent-cyan) !important;
}

/* Detected objects list */
.det-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0.8rem;
    margin: 0.3rem 0;
    background: rgba(0,212,255,0.05);
    border-left: 3px solid var(--accent-cyan);
    border-radius: 0 8px 8px 0;
    font-family: 'Exo 2', sans-serif;
}
.det-item-bird {
    border-left-color: #00ff88;
}
.det-item-drone {
    border-left-color: #ff4444;
}

/* Pulse animation for scanning */
@keyframes pulse-border {
    0%   { box-shadow: 0 0 0 0 rgba(0,212,255,0.6); }
    70%  { box-shadow: 0 0 0 10px rgba(0,212,255,0); }
    100% { box-shadow: 0 0 0 0 rgba(0,212,255,0); }
}

.scanning {
    animation: pulse-border 1.5s infinite;
    border-radius: 12px;
}

/* Radar sweep for loading */
@keyframes radarSweep {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
}
</style>

<!-- ── Animated Sky Scene ── -->
<div class="sky-scene">
    <div class="bird bird-1"></div>
    <div class="bird bird-2"></div>
    <div class="bird bird-3"></div>
    <div class="bird bird-4"></div>
    <div class="bird bird-5"></div>
    <div class="drone drone-1">🚁</div>
    <div class="drone drone-2">🚁</div>
</div>

<!-- ── Hero Header ── -->
<h1 class="hero-title">SKYSCOPE</h1>
<p class="hero-sub">Aerial Object Intelligence · Bird vs Drone Detection System</p>
<div class="header-divider"></div>
""", unsafe_allow_html=True)



@st.cache_resource
def load_models():
    cls_model  = tf.keras.models.load_model('best_classification_model.keras')
    yolo_model = YOLO('yolo_best.pt')
    return cls_model, yolo_model

try:
    cls_model, yolo_model = load_models()
    models_loaded = True
except Exception as e:
    st.warning(f"⚠️ Models not found. Using demo mode. ({e})")
    cls_model, yolo_model = None, None
    models_loaded = False

CLASS_NAMES = ['Bird', 'Drone']



with st.sidebar:
    st.markdown('<p class="sidebar-label">⬆ Upload Image</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "", type=["jpg", "jpeg", "png"],
        help="Upload a bird or drone aerial image"
    )

    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">⚙ Model Settings</p>', unsafe_allow_html=True)

    conf_threshold = st.slider("YOLO Confidence", 0.05, 0.95, 0.25, 0.05)
    iou_threshold  = st.slider("YOLO IoU Threshold", 0.1, 0.9, 0.45, 0.05)

    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">▶ Run Analysis</p>', unsafe_allow_html=True)
    run_cls  = st.button("🦅  Classify Image")
    run_yolo = st.button("🎯  Detect Objects")

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:#8ab4c8; line-height:1.8;'>
    <b style='color:#00d4ff;'>SKYSCOPE v2.0</b><br>
    Custom CNN + Transfer Learning<br>
    YOLOv8 Object Detection<br>
    Dataset: 3,319 aerial images<br>
    Classes: Bird · Drone
    </div>
    """, unsafe_allow_html=True)



if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col_img, col_res = st.columns([1.1, 1], gap="large")

    
    with col_img:
        st.markdown('<p class="section-title">📡 Input Frame</p>', unsafe_allow_html=True)
        st.image(image, use_container_width=True, caption="Uploaded aerial image")

        
        w, h = image.size
        st.markdown(f"""
        <div style="display:flex; gap:0.6rem; margin-top:0.8rem;">
            <div class="stat-box" style="flex:1">
                <div class="stat-value">{w}</div>
                <div class="stat-label">Width px</div>
            </div>
            <div class="stat-box" style="flex:1">
                <div class="stat-value">{h}</div>
                <div class="stat-label">Height px</div>
            </div>
            <div class="stat-box" style="flex:1">
                <div class="stat-value">{round(uploaded_file.size/1024, 1)}</div>
                <div class="stat-label">Size KB</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    
    with col_res:
        st.markdown('<p class="section-title">🔬 Analysis Results</p>', unsafe_allow_html=True)

        
        if run_cls:
            if not models_loaded:
                st.error("Classification model not loaded.")
            else:
                with st.spinner("🔍 Scanning aerial object..."):
                    time.sleep(0.3)
                    img_resized = image.resize((224, 224))
                    img_arr = np.array(img_resized, dtype=np.float32) / 255.0
                    img_arr = np.expand_dims(img_arr, 0)
                    pred = cls_model.predict(img_arr, verbose=0)[0][0]

                is_drone   = pred >= 0.5
                label      = "Drone" if is_drone else "Bird"
                confidence = float(pred) if is_drone else float(1 - pred)
                emoji      = "🚁" if is_drone else "🦅"
                badge_cls  = "pred-badge-drone" if is_drone else "pred-badge-bird"
                card_cls   = "prediction-drone" if is_drone else "prediction-bird"
                bar_cls    = "conf-bar-inner-drone" if is_drone else "conf-bar-inner-bird"

                st.markdown(f"""
                <div class="result-card {card_cls}">
                    <div style="text-align:center; margin-bottom:1rem;">
                        <span class="pred-badge {badge_cls}">{emoji} {label.upper()}</span>
                    </div>
                    <div style="margin-bottom:0.4rem; font-size:0.8rem; color:#8ab4c8; letter-spacing:0.1em; text-transform:uppercase;">
                        Confidence
                    </div>
                    <div class="conf-bar-outer">
                        <div class="{bar_cls}" style="width:{confidence*100:.1f}%"></div>
                    </div>
                    <div style="text-align:right; font-family:'Orbitron',monospace; font-size:1.1rem; color:{'#ff4444' if is_drone else '#00ff88'}; font-weight:700;">
                        {confidence*100:.2f}%
                    </div>
                    <div style="display:flex; gap:0.6rem; margin-top:1rem;">
                        <div class="stat-box" style="flex:1">
                            <div class="stat-value" style="font-size:1rem;">{'🚁' if is_drone else '🦅'}</div>
                            <div class="stat-label">Detected</div>
                        </div>
                        <div class="stat-box" style="flex:1">
                            <div class="stat-value" style="font-size:1rem; color:{'#ff4444' if is_drone else '#00ff88'};">{confidence*100:.1f}%</div>
                            <div class="stat-label">Certainty</div>
                        </div>
                        <div class="stat-box" style="flex:1">
                            <div class="stat-value" style="font-size:1rem; color:#ffd700;">CNN</div>
                            <div class="stat-label">Model</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        
        if run_yolo:
            if not models_loaded:
                st.error("YOLO model not loaded.")
            else:
                with st.spinner("🎯 Running object detection..."):
                    time.sleep(0.2)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                        image.save(tmp.name)
                        results = yolo_model.predict(
                            tmp.name, conf=conf_threshold, iou=iou_threshold, verbose=False
                        )

                annotated_bgr = results[0].plot()
                annotated_rgb = annotated_bgr[:, :, ::-1]

                st.markdown('<p class="section-title" style="margin-top:1rem;">🖼 Detection Output</p>', unsafe_allow_html=True)
                st.image(annotated_rgb, use_container_width=True, caption="YOLOv8 Detection")

                
                pil_ann = Image.fromarray(annotated_rgb)
                buf = BytesIO()
                pil_ann.save(buf, format="PNG")
                st.download_button(
                    label="⬇  Download Detection Result",
                    data=buf.getvalue(),
                    file_name="skyscope_detection.png",
                    mime="image/png"
                )

                
                boxes = results[0].boxes
                st.markdown('<p class="section-title" style="margin-top:1rem;">📋 Detected Objects</p>', unsafe_allow_html=True)

                if len(boxes) == 0:
                    st.markdown("""
                    <div class="result-card" style="text-align:center; color:#8ab4c8; font-size:0.9rem;">
                        No objects detected above confidence threshold.<br>
                        Try lowering the confidence slider.
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    det_html = ""
                    for box in boxes:
                        cls_id     = int(box.cls[0])
                        conf_val   = float(box.conf[0]) * 100
                        cls_name   = yolo_model.names[cls_id]
                        item_emoji = "🦅" if cls_name.lower() == "bird" else "🚁"
                        item_cls   = "det-item-bird" if cls_name.lower() == "bird" else "det-item-drone"
                        item_color = "#00ff88" if cls_name.lower() == "bird" else "#ff4444"
                        det_html += f"""
                        <div class="det-item {item_cls}">
                            <span>{item_emoji} <b>{cls_name}</b></span>
                            <span style="font-family:'Orbitron',monospace; color:{item_color}; font-size:0.85rem;">{conf_val:.1f}%</span>
                        </div>"""

                    st.markdown(f"""
                    <div class="result-card">
                        <div style="margin-bottom:0.5rem; font-size:0.75rem; color:#8ab4c8;">
                            {len(boxes)} object(s) detected
                        </div>
                        {det_html}
                    </div>
                    """, unsafe_allow_html=True)

        
        if not run_cls and not run_yolo:
            st.markdown("""
            <div class="result-card" style="text-align:center; padding:2.5rem;">
                <div style="font-size:3rem; margin-bottom:1rem;">🛰</div>
                <div style="font-family:'Orbitron',monospace; font-size:0.9rem; color:#8ab4c8; letter-spacing:0.15em;">
                    AWAITING ANALYSIS
                </div>
                <div style="margin-top:0.8rem; font-size:0.8rem; color:#4a6878; line-height:1.6;">
                    Use the sidebar buttons to run<br>
                    classification or detection
                </div>
            </div>
            """, unsafe_allow_html=True)

else:
    
    st.markdown("""
    <div style="max-width:700px; margin:2rem auto; text-align:center;">
        <div class="result-card" style="padding:3rem 2rem;">
            <div style="font-size:4rem; margin-bottom:1.5rem; animation: float 3s ease-in-out infinite;">🦅</div>
            <div style="font-family:'Orbitron',monospace; font-size:1rem; color:#00d4ff; letter-spacing:0.2em; margin-bottom:1rem;">
                UPLOAD AN IMAGE TO BEGIN
            </div>
            <div style="font-size:0.85rem; color:#8ab4c8; line-height:1.8;">
                SkyScope uses deep learning to classify aerial objects<br>
                as <b style='color:#00ff88;'>Birds</b> or <b style='color:#ff4444;'>Drones</b> with high precision.
            </div>
            <div style="display:flex; justify-content:center; gap:2rem; margin-top:2rem;">
                <div>
                    <div style="font-size:2rem;">🦅</div>
                    <div style="font-size:0.7rem; color:#00ff88; letter-spacing:0.1em; margin-top:0.3rem;">BIRD</div>
                </div>
                <div style="font-size:1.5rem; color:#4a6878; padding-top:0.5rem;">VS</div>
                <div>
                    <div style="font-size:2rem;">🚁</div>
                    <div style="font-size:0.7rem; color:#ff4444; letter-spacing:0.1em; margin-top:0.3rem;">DRONE</div>
                </div>
            </div>
        </div>
    </div>
    <style>
    @keyframes float {
        0%, 100% { transform: translateY(0); }
        50%       { transform: translateY(-12px); }
    }
    </style>
    """, unsafe_allow_html=True)

    
    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in zip([c1, c2, c3, c4],
                                ["3,319", "2", "YOLOv8", "4"],
                                ["Training Images", "Classes", "Detection Model", "CNN Models"]):
        col.markdown(f"""
        <div class="stat-box">
            <div class="stat-value">{val}</div>
            <div class="stat-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)
