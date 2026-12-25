"""
Streamlit Web Application: Semiconductor Wafer Defect Detection & Explainability.

Interactive dashboard featuring:
- Wafer Map Generator (all 9 WM-811K defect classes) & Custom File Uploader (.npy, .png).
- 3-Column Diagnostic Layout:
    1. Color-Coded Wafer Map (Dark background, Green passing dies, Red defective dies) + Fab metrics.
    2. Grad-CAM Explainability Heatmap overlay.
    3. Prediction Results (Confidence distribution bar chart + Root-Cause Manufacturing Insights).
- Performance & Viva Tabs: Training history, confusion matrix, and academic defense guide.
"""

import sys
import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import streamlit as st

# Base Project Directory (ensures paths work from any working directory)
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

MODEL_PATH = str(BASE_DIR / "models" / "wafer_cnn_best.keras")
HISTORY_IMG = str(BASE_DIR / "outputs" / "training_history.png")
CM_IMG = str(BASE_DIR / "outputs" / "confusion_matrix.png")
REP_TXT = str(BASE_DIR / "outputs" / "classification_report.txt")

from dataset import (
    DEFECT_CLASSES,
    generate_single_synthetic_wafer,
    one_hot_encode_wafers
)
from gradcam import wafer_to_rgb, make_gradcam_heatmap, overlay_gradcam

# ---------------------------------------------------------
# Root-Cause Manufacturing Insights & Corrective Actions
# ---------------------------------------------------------
ROOT_CAUSE_INSIGHTS = {
    'Center': {
        'equipment': 'Rapid Thermal Annealing (RTA) / Chemical Vapor Deposition (CVD) / CMP',
        'mechanism': (
            'Thermal non-uniformity during rapid thermal annealing, gas stagnation near center showerhead '
            'in PECVD chamber, or center-driven CMP slurry over-accumulation causing dielectric erosion.'
        ),
        'action': (
            'Inspect gas showerhead nozzles for center clogging; recalibrate center wafer chuck heating zones; '
            'adjust CMP retaining ring pressure profile.'
        ),
        'severity': 'Medium-High'
    },
    'Donut': {
        'equipment': 'Plasma Etch (RIE) / Spin Coater / Thermal Susceptor',
        'mechanism': (
            'Radial thermal gradient across wafer susceptor during high-power etch, non-uniform RF plasma coupling, '
            'or photoresist dispense acceleration causing radial thickness striations (viscosity mismatch).'
        ),
        'action': (
            'Recalibrate RF impedance matching network; balance helium backside cooling gas pressure; '
            'optimize spin-coating acceleration and solvent vapor dry.'
        ),
        'severity': 'Medium'
    },
    'Edge-Loc': {
        'equipment': 'Wafer Handling Robot / Mechanical Clamps / Edge Bead Removal (EBR)',
        'mechanism': (
            'Mechanical stress or micro-chipping from vacuum robotic end-effector fingers, wafer notch clamp pinching, '
            'or EBR chemical solvent overspray dripping onto active periphery dies.'
        ),
        'action': (
            'Inspect robotic end-effector alignment and vacuum grip pressure; check cassette FOUP slot tolerances; '
            're-align EBR dispense nozzle angle and solvent flow rate.'
        ),
        'severity': 'Medium'
    },
    'Edge-Ring': {
        'equipment': 'Plasma Etcher / Edge Exclusion Ring / CMP Polishing Head',
        'mechanism': (
            'Plasma density fall-off at wafer boundaries, degraded quartz edge-exclusion focus ring, '
            'or polishing pad rebound and slurry hydrodynamics during Chemical Mechanical Planarization.'
        ),
        'action': (
            'Replace degraded silicon/quartz focus rings; adjust edge multi-zone gas injection ratios; '
            'tune CMP outer air-bladder zone pressure.'
        ),
        'severity': 'High'
    },
    'Loc': {
        'equipment': 'Photolithography Stepper / Gas Delivery Showerhead',
        'mechanism': (
            'Localized particulate contamination from chamber condensation droplet, or a physical pinhole/micro-defect '
            'on the photolithography reticle (photomask) transferring defects repeatedly.'
        ),
        'action': (
            'Perform photomask reticle inspection and deep UV clean; verify chamber in-situ particle monitoring (ISPM); '
            'clean gas showerhead faceplate.'
        ),
        'severity': 'Medium'
    },
    'Random': {
        'equipment': 'Cleanroom Air Handling (HVAC) / Wet Chemical Baths',
        'mechanism': (
            'Airborne micro-particulate contamination (>0.1 μm) due to HEPA/ULPA filter degradation, '
            'particulates in liquid chemical baths, or erratic electrical probe needle contact resistance.'
        ),
        'action': (
            'Verify cleanroom ISO Class 1 compliance and laminar airflow velocity; replace wet bench recirculating filters; '
            'clean and re-planarize electrical test probe card needles.'
        ),
        'severity': 'Low-Medium'
    },
    'Scratch': {
        'equipment': 'Robotic Transfer Arm / Wafer Cassette (FOUP) / CMP Slurry',
        'mechanism': (
            'Physical mechanical abrasion from robotic arm transfer misalignment, wafer sliding in FOUP slots during transport, '
            'or large agglomerated abrasive silica/ceria grains dragged during CMP.'
        ),
        'action': (
            'Re-teach robot arm kinematic transfer coordinates; inspect FOUP slot teeth for burrs; '
            'replace CMP slurry point-of-use filters to trap slurry agglomerations.'
        ),
        'severity': 'High'
    },
    'Near-full': {
        'equipment': 'Furnace / Lithography Exposure Source / Vacuum System',
        'mechanism': (
            'Catastrophic fab line incident: extreme exposure dose/focus drift, severe furnace tube thermal runaway, '
            'vacuum breach during metallization, or wrong recipe script execution.'
        ),
        'action': (
            'Immediate tool hold; inspect wafer exposure log file; verify furnace temperature thermocouple calibration; '
            'audit recipe version control.'
        ),
        'severity': 'Critical'
    },
    'none': {
        'equipment': 'Baseline Fabrication Line (All Tools)',
        'mechanism': (
            'Process operating within nominal Statistical Process Control (SPC) 6-sigma limits. '
            'High yield passing wafer with no systematic spatial defect signatures.'
        ),
        'action': (
            'Release wafer batch to dicing and packaging assembly; maintain standard preventive maintenance (PM) schedules.'
        ),
        'severity': 'Normal (Passing)'
    }
}

# ---------------------------------------------------------
# Streamlit App Configuration & Custom Theme
# ---------------------------------------------------------
st.set_page_config(
    page_title="Wafer Defect Detection & Explainability",
    page_icon="https://img.icons8.com/fluency/96/integrated-circuit.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Fab Aesthetic)
st.markdown("""
<style>
    .main {
        background-color: #0b0f19;
    }
    .metric-card {
        background: linear-gradient(135deg, #131c2e, #1e293b);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }
    .metric-title {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 1.6rem;
        font-weight: 700;
    }
    .badge-success {
        background-color: #065f46;
        color: #34d399;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
    }
    .badge-danger {
        background-color: #7f1d1d;
        color: #f87171;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
    }
    .badge-warning {
        background-color: #78350f;
        color: #fbbf24;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
    }
    .insight-card {
        background: #111827;
        border-left: 4px solid #38bdf8;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        margin-top: 12px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e293b;
        border-radius: 6px;
        padding: 8px 16px;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0284c7 !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_trained_model(model_path=MODEL_PATH):
    """
    Loads and caches the compiled Keras CNN model.
    """
    if not os.path.exists(model_path):
        return None
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def run_prediction(model, wafer_2d):
    """
    Preprocesses wafer map, runs CNN inference, and generates Grad-CAM heatmap.
    """
    # Convert to one-hot 3-channel tensor
    one_hot_tensor = one_hot_encode_wafers(wafer_2d)
    input_batch = np.expand_dims(one_hot_tensor, axis=0)

    # Predict class probabilities
    pred_probs = model.predict(input_batch, verbose=0)[0]
    pred_idx = int(np.argmax(pred_probs))
    pred_class = DEFECT_CLASSES[pred_idx]
    confidence = float(pred_probs[pred_idx])

    # Compute Grad-CAM Heatmap
    heatmap = make_gradcam_heatmap(input_batch, model, last_conv_layer_name="conv2d_2", pred_index=pred_idx)
    overlay = overlay_gradcam(wafer_2d, heatmap, alpha=0.55)

    return pred_class, confidence, pred_probs, heatmap, overlay


# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.image("https://img.icons8.com/fluency/96/integrated-circuit.png", width=64)
st.sidebar.title("Wafer Metrology")
st.sidebar.caption("Automated Defect Classification (ADC) & Explainability")

model = load_trained_model(MODEL_PATH)

if model is not None:
    st.sidebar.success("Working CNN Model Loaded (`wafer_cnn_best.keras`)")
else:
    st.sidebar.warning(f"Model not found at `{MODEL_PATH}`.")
    st.sidebar.info("Run `python src/train.py` from the terminal to train the model.")

st.sidebar.markdown("---")
st.sidebar.subheader("Input Source")
input_mode = st.sidebar.radio(
    "Select Wafer Source:",
    ("Synthetic Wafer Generator", "Upload Wafer Map (.npy / .png)"),
    index=0
)

wafer_map = None
selected_ground_truth = None

if input_mode == "Synthetic Wafer Generator":
    defect_selection = st.sidebar.selectbox(
        "Choose Defect Class:",
        ["Random Pattern"] + DEFECT_CLASSES,
        index=0
    )
    
    seed_val = st.sidebar.slider("Random Variation Seed", 1, 9999, 42)
    
    if defect_selection == "Random Pattern":
        rng_seed = np.random.RandomState(seed_val)
        actual_class = rng_seed.choice(DEFECT_CLASSES)
    else:
        actual_class = defect_selection
        
    selected_ground_truth = actual_class
    wafer_map = generate_single_synthetic_wafer(actual_class, img_size=(64, 64), seed=seed_val)

else:
    uploaded_file = st.sidebar.file_uploader("Upload Wafer (.npy or .png)", type=["npy", "png", "jpg"])
    if uploaded_file is not None:
        filename = uploaded_file.name
        if filename.endswith(".npy"):
            raw_data = np.load(uploaded_file)
            if raw_data.ndim > 2:
                raw_data = raw_data[0]
            wafer_map = cv2.resize(raw_data.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST)
        else:
            image = Image.open(uploaded_file).convert("L")
            img_arr = np.array(image)
            img_arr = cv2.resize(img_arr, (64, 64), interpolation=cv2.INTER_NEAREST)
            # Map grayscale to {0, 1, 2}
            wafer_map = np.zeros((64, 64), dtype=np.uint8)
            wafer_map[img_arr > 30] = 1
            wafer_map[img_arr > 180] = 2

# ---------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------
tab_inspect, tab_perf, tab_gallery, tab_viva = st.tabs([
    "🔍 Wafer Diagnostic & Explainability",
    "📊 Model Performance & Metrics",
    "🖼️ Defect Taxonomy Explorer",
    "🎓 Academic Viva / Defense Notes",
])

# =========================================================
# TAB 1: Single Wafer Diagnostic & Explainability
# =========================================================
with tab_inspect:
    st.markdown("### Automated Wafer Inspection Dashboard")
    st.markdown("Real-time deep learning defect classification with Grad-CAM gradient attribution.")

    if wafer_map is None:
        st.info("Please select or upload a wafer map from the sidebar to begin analysis.")
    else:
        # Die Statistics
        total_dies = int(np.sum(wafer_map > 0))
        defect_dies = int(np.sum(wafer_map == 2))
        passing_dies = int(np.sum(wafer_map == 1))
        defect_rate = (defect_dies / (total_dies + 1e-9)) * 100

        # High-level Metrics Row
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        with mcol1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Active Dies</div>
                <div class="metric-value">{total_dies}</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Passing Dies</div>
                <div class="metric-value" style="color:#34d399;">{passing_dies}</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Defective Dies</div>
                <div class="metric-value" style="color:#f87171;">{defect_dies}</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Defect Yield Loss</div>
                <div class="metric-value">{defect_rate:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 3-Column Diagnostic Layout
        col1, col2, col3 = st.columns([1.1, 1.1, 1.4], gap="large")

        # COLUMN 1: Original Wafer Map
        with col1:
            st.markdown("#### 1. Color-Coded Wafer Map")
            wafer_rgb = wafer_to_rgb(wafer_map)
            # Scale up for crisp visualization
            display_img = cv2.resize(wafer_rgb, (320, 320), interpolation=cv2.INTER_NEAREST)
            st.image(display_img, use_container_width=True)
            
            st.caption(
                "**Legend:** (Black) Dark Background (0) | (Green) Passing Die (1) | (Red) Defective Die (2)"
            )
            if selected_ground_truth:
                st.markdown(f"**Synthesized Class:** `{selected_ground_truth}`")

        # RUN INFERENCE
        if model is not None:
            pred_class, confidence, pred_probs, heatmap, overlay = run_prediction(model, wafer_map)
            
            # COLUMN 2: Grad-CAM Explainability
            with col2:
                st.markdown("#### 2. Grad-CAM Attention Heatmap")
                overlay_display = cv2.resize(overlay, (320, 320), interpolation=cv2.INTER_NEAREST)
                st.image(overlay_display, use_container_width=True)
                st.caption(
                    "**Grad-CAM Layer:** `conv2d_2` | Warm regions (Red/Yellow) highlight spatial features "
                    "that dictated the CNN's classification."
                )

            # COLUMN 3: Predictions & Root-Cause Insights
            with col3:
                st.markdown("#### 3. AI Prediction & Fab Insights")
                
                # Confidence Badge
                is_passing = (pred_class == 'none')
                badge_style = "badge-success" if is_passing else "badge-danger"
                
                st.markdown(f"""
                <div style="background:#1e293b; border:1px solid #334155; padding:12px 16px; border-radius:8px; margin-bottom:12px;">
                    <div style="font-size:0.85rem; color:#94a3b8; margin-bottom:4px;">PREDICTED PATTERN</div>
                    <div style="font-size:1.4rem; font-weight:700; color:#f8fafc;">
                        {pred_class} <span class="{badge_style}" style="font-size:0.9rem; margin-left:8px;">{confidence*100:.1f}% Confidence</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Horizontal Probability Distribution
                fig, ax = plt.subplots(figsize=(6, 3.2), dpi=200)
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#1e293b')

                y_pos = np.arange(len(DEFECT_CLASSES))
                bar_colors = ['#38bdf8' if c != pred_class else '#f43f5e' for c in DEFECT_CLASSES]
                bars = ax.barh(y_pos, pred_probs, color=bar_colors, height=0.65, edgecolor='#334155')

                ax.set_yticks(y_pos)
                ax.set_yticklabels(DEFECT_CLASSES, color='#e2e8f0', fontsize=8, fontweight='medium')
                ax.set_xlim(0, 1.05)
                ax.tick_params(colors='#e2e8f0', labelsize=8)
                ax.xaxis.grid(True, linestyle='--', alpha=0.3, color='#94a3b8')
                for spine in ax.spines.values():
                    spine.set_color('#475569')

                # Annotate bars
                for bar in bars:
                    w = bar.get_width()
                    if w > 0.05:
                        ax.text(w + 0.02, bar.get_y() + bar.get_height()/2, f"{w*100:.1f}%",
                                va='center', ha='left', color='#f8fafc', fontsize=7, fontweight='bold')

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                # Root-Cause Manufacturing Insight
                insight = ROOT_CAUSE_INSIGHTS.get(pred_class, ROOT_CAUSE_INSIGHTS['none'])
                st.markdown(f"""
                <div class="insight-card">
                    <div style="font-size:0.8rem; font-weight:700; color:#38bdf8; text-transform:uppercase;">
                        Root-Cause Engineering Diagnosis ({pred_class})
                    </div>
                    <div style="font-size:0.85rem; color:#cbd5e1; margin-top:4px;">
                        <b>Suspect Tool:</b> {insight['equipment']}
                    </div>
                    <div style="font-size:0.85rem; color:#cbd5e1; margin-top:4px;">
                        <b>Physical Mechanism:</b> {insight['mechanism']}
                    </div>
                    <div style="font-size:0.85rem; color:#facc15; margin-top:6px;">
                        <b>Corrective Action:</b> {insight['action']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        else:
            with col2:
                st.info("Train the model via `python src/train.py` to view Grad-CAM heatmaps.")
            with col3:
                st.info("Predictions will appear once the trained model checkpoint is available.")

# =========================================================
# TAB 2: Model Performance & Metrics
# =========================================================
with tab_perf:
    st.markdown("### Model Evaluation & Validation Metrics")
    st.markdown("Evaluation metrics generated on unseen stratified test set.")

    col_hist, col_cm = st.columns(2)

    with col_hist:
        st.markdown("#### Training & Validation History")
        if os.path.exists(HISTORY_IMG):
            st.image(HISTORY_IMG, use_container_width=True)
        else:
            st.info("Training history plot will be generated after running `train.py`.")

    with col_cm:
        st.markdown("#### Normalized Confusion Matrix")
        if os.path.exists(CM_IMG):
            st.image(CM_IMG, use_container_width=True)
        else:
            st.info("Confusion matrix heatmap will be generated after running `train.py`.")

    st.markdown("---")
    st.markdown("#### Test Set Classification Report")
    if os.path.exists(REP_TXT):
        with open(REP_TXT, "r") as f:
            content = f.read()
        st.code(content, language="text")
    else:
        st.info("Run `python src/train.py` to produce publication classification reports.")

# =========================================================
# TAB 3: Defect Taxonomy Explorer
# =========================================================
with tab_gallery:
    st.markdown("### WM-811K Defect Pattern Gallery")
    st.markdown("Synthetic visual signatures for all 9 semiconductor wafer defect classes.")

    rows = [DEFECT_CLASSES[i:i+3] for i in range(0, len(DEFECT_CLASSES), 3)]
    for row in rows:
        cols = st.columns(len(row))
        for col, c_name in zip(cols, row):
            with col:
                sample_map = generate_single_synthetic_wafer(c_name, img_size=(64, 64), seed=101)
                sample_rgb = wafer_to_rgb(sample_map)
                sample_display = cv2.resize(sample_rgb, (220, 220), interpolation=cv2.INTER_NEAREST)
                st.markdown(f"**Pattern: `{c_name}`**")
                st.image(sample_display, use_container_width=True)
                st.caption(ROOT_CAUSE_INSIGHTS[c_name]['mechanism'][:110] + "...")

# =========================================================
# TAB 4: Academic Viva / Defense Notes
# =========================================================
with tab_viva:
    st.markdown("### 🎓 Academic Viva & Technical Defense Cheat Sheet")
    st.markdown("Key questions, architectural justifications, and semiconductor domain knowledge.")

    st.markdown("""
    #### 1. Why use 3 channels instead of a single grayscale channel?
    **Answer:** A semiconductor wafer map contains **categorical discrete values** ($0=$ Blank background, $1=$ Passing die, $2=$ Defective die). 
    If treated as a scalar grayscale image ($0, 1, 2$), the neural network would erroneously interpret numerical ordering and distance (e.g., that a defective die $2$ is "twice" a normal die $1$, or that background is closer to normal than defective). 
    Converting to a **3-channel one-hot tensor** $(64, 64, 3)$ eliminates false ordinality and allows convolutional kernels to independently learn spatial relationships between blank borders, passing dies, and defective clusters.

    #### 2. Why is `cv2.INTER_NEAREST` required during resizing?
    **Answer:** Standard bilinear or bicubic interpolation creates fractional interpolated pixel values (e.g., $1.4$ or $0.7$) at die boundaries. 
    Nearest-neighbor interpolation (`cv2.INTER_NEAREST`) preserves the exact discrete integer labels ($0, 1, 2$), preventing synthetic defect artifacts.

    #### 3. Why `GlobalAveragePooling2D` instead of `Flatten`?
    **Answer:** 
    1. **Parameter Reduction:** Flattening $(8, 8, 128) = 8,192$ activations into a Dense layer requires over $1$ million parameters. Global Average Pooling (GAP) collapses spatial dimensions into $128$ features, reducing parameters to just $\sim 111\\text{k}$.
    2. **Overfitting Prevention:** GAP enforces spatial feature regularization and makes the CNN invariant to minor spatial translations.
    3. **Grad-CAM Compatibility:** GAP aligns directly with class activation mapping principles by relating pooled feature weights to final output scores.

    #### 4. How does Grad-CAM work mathematically?
    **Answer:** Grad-CAM calculates the gradient of the predicted class score $y^c$ with respect to the feature map activations $A^k$ of the final convolutional layer:
    $$\\alpha_k^c = \\frac{1}{Z} \\sum_{i} \\sum_{j} \\frac{\\partial y^c}{\\partial A_{i,j}^k}$$
    These weights $\\alpha_k^c$ represent the importance of feature channel $k$. The final heatmap is computed as:
    $$L_{\\text{Grad-CAM}}^c = \\text{ReLU}\\left(\\sum_{k} \\alpha_k^c A^k\\right)$$
    The $\\text{ReLU}$ ensures only features that positively influence the target class are highlighted.

    #### 5. How are class imbalances handled?
    **Answer:** In real fab data (WM-811K), passing wafers (`none`) account for $>80\\%$ of all samples. We apply balanced class weighting via:
    $$w_c = \\frac{N_{\\text{total}}}{N_{\\text{classes}} \\times N_c}$$
    This penalizes misclassifications on rare defect classes like `Scratch` and `Donut` proportionally during gradient descent.
    """)
