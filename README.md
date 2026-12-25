# Semiconductor Wafer Defect Detection Using CNN & Grad-CAM

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow 2.15+](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Deep Learning system for **Automated Defect Classification (ADC)** and spatial yield metrology in semiconductor fabrication lines. Built with **TensorFlow/Keras** and **Streamlit**, this project identifies spatial defect patterns on silicon wafer maps (WM-811K benchmark), explains predictions using **Grad-CAM (Gradient-weighted Class Activation Mapping)**, and provides root-cause manufacturing failure insights for fab process engineers.

---

## 📌 Table of Contents
1. [Project Overview & Motivation](#-project-overview--motivation)
2. [Project Architecture & File Structure](#-project-architecture--file-structure)
3. [The 9 Semiconductor Defect Classes](#-the-9-semiconductor-defect-classes)
4. [Data Pipeline & Synthetic Generator](#-data-pipeline--synthetic-generator)
5. [Deep Learning Model Architecture](#-deep-learning-model-architecture)
6. [Explainable AI with Grad-CAM](#-explainable-ai-with-grad-cam)
7. [Streamlit Interactive Web Application](#-streamlit-interactive-web-application)
8. [Installation & Execution Guide](#-installation--execution-guide)
9. [Viva / Oral Examination Preparation Notes](#-viva--oral-examination-preparation-notes)

---

## 🔬 Project Overview & Motivation

In modern semiconductor manufacturing (e.g., TSMC, Intel, Samsung), a single $300\,\text{mm}$ silicon wafer contains hundreds to thousands of individual integrated circuit (IC) dies. During multi-step fabrication (photolithography, chemical vapor deposition, plasma etching, chemical mechanical planarization, ion implantation), equipment malfunctions and particulate contamination imprint **characteristic spatial defect signatures** across the wafer.

Identifying these spatial defect patterns is critical for **Yield Engineering**:
- **Manual inspection** by fab technicians is slow, expensive, and subjective.
- **Automated Defect Classification (ADC)** using Convolutional Neural Networks (CNN) classifies wafer maps in milliseconds.
- **Explainable AI (Grad-CAM)** localizes the exact defect clusters that triggered the classification, giving process engineers the root-cause diagnostics needed for immediate tool maintenance.

---

## 📁 Project Architecture & File Structure

```
wafer_defect_detection/
├── src/
│   ├── __init__.py           # Package initializer
│   ├── dataset.py           # WM-811K loader, synthetic generator, 3-channel one-hot encoder
│   ├── model.py             # Custom lightweight 3-block CNN architecture
│   ├── train.py             # Training pipeline, class weights, callbacks, evaluation plots
│   └── gradcam.py           # Grad-CAM heatmap generator and wafer overlay
├── server.py                # FastAPI web backend serving interactive UI + CNN/Grad-CAM APIs
├── static/
│   ├── index.html           # Interactive HTML5 single-page web application
│   ├── styles.css           # Dark semiconductor fab metrology styling
│   └── app.js               # Live canvas painter, API client, and probability charts
├── app.py                   # Legacy Streamlit dashboard
├── predict.py               # Command-line inference tester
├── requirements.txt         # Core dependencies
├── README.md                # Comprehensive documentation and viva notes
├── data/                    # Dataset storage (real LSWMD.pkl or auto-generated synthetic data)
├── models/                  # Saved best model (wafer_cnn_best.keras)
└── outputs/                 # Publication-ready plots (history, confusion matrix, report)
```

---

## 🏷️ The 9 Semiconductor Defect Classes

Based on the industry-standard **WM-811K (Mixed-Type Wafer Defect Dataset)** benchmark:

| Defect Pattern | Visual Signature | Suspect Equipment / Root Cause |
|---|---|---|
| **Center** | Cluster in wafer core | Thermal non-uniformity during Rapid Thermal Anneal (RTA), gas flow stagnation in CVD showerhead. |
| **Donut** | Toroidal ring around center | Radial thermal gradients across susceptor, RF plasma non-uniform coupling, photoresist striation. |
| **Edge-Loc** | Localized cluster on perimeter | Wafer handling end-effector pinching, edge clamp stress, Edge Bead Removal (EBR) solvent overspray. |
| **Edge-Ring** | Continuous circumferential band | Plasma density fall-off at chamber edge, degraded quartz focus ring, CMP polishing pad rebound. |
| **Loc** | Off-center localized cluster | Particle drop from gas showerhead, photomask/reticle pinhole contamination. |
| **Random** | Uniform Poisson defect scatter | Cleanroom airborne particulates (>0.1 μm), liquid bath contamination, probe card contact resistance. |
| **Scratch** | Linear/curved streak across dies | Mechanical wafer handling robot misalignment, FOUP slot friction, CMP slurry agglomeration drag. |
| **Near-full** | Massive defect saturation (>75%) | Catastrophic tool failure, furnace thermal runaway, wrong recipe execution, severe lithography dose drift. |
| **none** | Clean wafer (passing) | Fabrication process operating within Statistical Process Control (SPC) 6-sigma limits. |

---

## ⚙️ Data Pipeline & Synthetic Generator

### 1. The Real WM-811K Dataset (`LSWMD.pkl`)
- Contains 811,472 wafer maps from real semiconductor fabrication lines.
- Wafer maps use discrete die values:
  - `0`: Blank / Outside Wafer
  - `1`: Normal / Passing Die
  - `2`: Defective Die

### 2. Built-in Synthetic Generator Fallback
If `data/LSWMD.pkl` is not present locally, `src/dataset.py` automatically synthesizes a **4,500-sample balanced dataset** (500 samples per class across all 9 classes).
- Circular wafer boundaries with radius $R \approx 28$ on a $64 \times 64$ grid.
- Physically accurate defect pattern simulation using bivariate Gaussian distributions, angular sector constraints, polynomial curve scratches, and Poisson noise.
- **100% runnable out of the box with zero manual data downloads.**

### 3. Discrete One-Hot Tensor Encoding
Standard computer vision models treat images as scalar grayscale arrays $[0, 255]$. However, wafer die numbers $(0, 1, 2)$ are **categorical labels**, not intensities!
- **Channel 0**: $(wafer == 0) \to$ Blank background / Exclusion zone
- **Channel 1**: $(wafer == 1) \to$ Passing die
- **Channel 2**: $(wafer == 2) \to$ Defective die
- Resulting shape: `(64, 64, 3)` in `float32`.

### 4. Preservation of Discrete Values
All wafer maps are resized using `cv2.INTER_NEAREST`. Standard bilinear or bicubic interpolation creates fractional values ($1.3$, $0.6$) that corrupt discrete categorical states.

---

## 🧠 Deep Learning Model Architecture

The custom 3-block CNN is designed for lightweight, high-accuracy inference:

```
Input: (64, 64, 3)
  │
  ├── Block 1: Conv2D(32, 3x3, same) ──> BatchNorm ──> MaxPool2D(2x2)  [Output: 32x32x32]
  │
  ├── Block 2: Conv2D(64, 3x3, same) ──> BatchNorm ──> MaxPool2D(2x2)  [Output: 16x16x64]
  │
  ├── Block 3: Conv2D(128, 3x3, same) ─> BatchNorm ──> MaxPool2D(2x2)  [Output: 8x8x128]  <-- [Grad-CAM Layer]
  │
  └── Head:    GlobalAveragePooling2D ──> Dense(128, relu) ──> Dropout(0.4) ──> Dense(9, softmax)
```

### Parameter Breakdown
- Total Parameters: **111,817 (~436 KB)**
- Trainable Parameters: **111,369**
- Highly optimized for real-time CPU/GPU inference (<15 ms per wafer).

---

## 🔍 Explainable AI with Grad-CAM

Grad-CAM provides visual accountability for safety-critical semiconductor yields.

1. **Feature Extraction:** Extracts activation maps $A^k$ from the final convolutional layer (`conv2d_2`).
2. **Gradient Computation:** Computes gradients of the target class score $y^c$ with respect to each activation map $A^k$:
   $$\frac{\partial y^c}{\partial A^k}$$
3. **Global Average Pooling of Gradients:** Calculates neuron importance weights:
   $$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^{u} \sum_{j=1}^{v} \frac{\partial y^c}{\partial A_{i,j}^k}$$
4. **Weighted Combination & Rectification:**
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
   The ReLU filter isolates features that positively support the predicted class.
5. **Superimposition:** The heatmap is resized to $(64, 64)$, color-mapped using `cv2.COLORMAP_JET`, and superimposed onto the wafer disk with the background masked out.

---

## 💻 Interactive Web Application (FastAPI + HTML5/JS)

The interactive web application (`server.py` + `static/`) provides a real-time full-stack experience without page reloads:
1. **3 Interactive Input Modes**:
   - **Synthesize:** Generate wafers for any of the 9 defect patterns with variation seeds and instant CNN classification.
   - **Draw Live:** Paint defects or normal dies directly onto the interactive 64×64 circular wafer HTML5 `<canvas>` and watch the CNN + Grad-CAM classify your drawing in real time.
   - **Upload:** Drag-and-drop custom `.npy` arrays or `.png`/`.jpg` wafer images.
2. **3-Column Diagnostic Studio**:
   - **Column 1:** Interactive Wafer Map Inspector with live die `(Row, Col)` hover readout and yield KPIs.
   - **Column 2:** Live Grad-CAM explainability overlay with adjustable opacity slider, colormaps (`JET`, `INFERNO`, `PLASMA`, `TURBO`, `HOT`), and Overlay/Raw Heatmap toggle.
   - **Column 3:** Predicted class, animated confidence score bars across all 9 classes, and **Root-Cause Manufacturing Insights** with corrective maintenance actions.
3. **Performance, Taxonomy & Viva Tabs**:
   - Training history curves, normalized confusion matrix, and classification report.
   - Interactive 9-class taxonomy gallery with one-click *"Inspect in Studio"*.
   - Comprehensive architecture & viva cheat sheet.

---

## 🚀 Installation & Execution Guide

### 1. Clone & Set Up Environment
```bash
# Clone or navigate to the project directory
cd wafer_defect_detection

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the CNN Model
Run the automated training and evaluation pipeline:
```bash
python src/train.py --epochs 18 --batch_size 64
```
*Note: If `data/LSWMD.pkl` is absent, the script will automatically generate 4,500 balanced synthetic samples, train the model, evaluate on the test set, and save plots to `outputs/`.*

### 3. Launch the Interactive Web App (Recommended)
```bash
python server.py
```
Open your browser at `http://localhost:8000`.

---

## 🎓 Viva / Oral Examination Preparation Notes

### Top 10 Frequently Asked Technical Questions & Answers

#### Q1: Why is wafer map defect pattern classification important in semiconductor manufacturing?
**A:** In semiconductor fabs, manufacturing defects are rarely purely random; equipment anomalies leave distinct geometric footprints (e.g., thermal rings, robotic scratches, nozzle clogs). Classifying these spatial patterns enables **Automated Defect Classification (ADC)**, allowing fab engineers to rapidly pinpoint failing tools, reduce yield loss, and save millions of dollars in scrapped silicon.

#### Q2: Why encode wafer maps into 3 channels instead of a single grayscale channel?
**A:** Wafer map pixel values $(0, 1, 2)$ represent **discrete categorical states** (Blank, Normal, Defective), not continuous scalar intensities. A single grayscale channel imposes false numerical order and distance (e.g., implying that Defective die $2$ is "twice" a Normal die $1$). One-hot encoding into a 3-channel tensor $(64, 64, 3)$ eliminates false ordinality and allows convolutional filters to independently process each categorical state.

#### Q3: Why is `cv2.INTER_NEAREST` strictly required when resizing wafer maps?
**A:** Standard bilinear or bicubic interpolation computes weighted averages of neighboring pixels, creating fractional values (e.g., $0.7, 1.4$) that do not correspond to any valid wafer state. Nearest-neighbor interpolation preserves discrete integer classes ($0, 1, 2$).

#### Q4: Why use `GlobalAveragePooling2D` instead of `Flatten` before the Dense layers?
**A:** 
1. **Dramatic Parameter Reduction:** Flattening $(8, 8, 128) = 8,192$ units into a Dense(128) layer creates over $1,000,000$ parameters. Global Average Pooling collapses each feature map to its spatial mean, requiring only $\sim 16,500$ parameters for the Dense layer.
2. **Combats Overfitting:** GAP acts as a structural regularizer by enforcing spatial feature consistency.
3. **Translation Invariance:** It retains overall spatial feature presence regardless of minor positional shifts.

#### Q5: How does Grad-CAM produce explainable heatmaps?
**A:** Grad-CAM calculates the gradient of the predicted class logit with respect to the feature map activations of the last convolutional layer. These gradients are globally pooled to yield importance weights for each channel. A weighted sum of the feature maps followed by a ReLU operation produces a 2D coarse activation map highlighting the specific regions that contributed positively to the classification.

#### Q6: Why target the last convolutional layer (`conv2d_2`) for Grad-CAM?
**A:** The final convolutional layer captures the richest combination of **high-level semantic concepts** (patterns, shapes, clusters) while still retaining **spatial positioning**. Subsequent dense layers discard spatial coordinate structures entirely.

#### Q7: How do you address class imbalance in the WM-811K dataset?
**A:** In real semiconductor datasets, passing wafers (`none`) constitute over $80\%$ of all fabricated wafers, while classes like `Scratch` or `Donut` are rare. We mitigate this using balanced class weighting via `sklearn.utils.class_weight.compute_class_weight`:
$$w_c = \frac{N_{\text{total}}}{N_{\text{classes}} \times N_c}$$
This penalizes misclassifications on minority classes proportionally during loss computation.

#### Q8: What fabrication equipment failure causes an `Edge-Ring` defect?
**A:** `Edge-Ring` defects are typically caused by:
1. Plasma density drop-off or gas flow non-uniformity near chamber boundaries in reactive ion etching (RIE).
2. Degraded quartz/silicon focus rings that surround the wafer chuck.
3. Polishing pad rebound and hydrodynamic slurry edge effects during Chemical Mechanical Planarization (CMP).

#### Q9: What causes a `Scratch` defect on a wafer?
**A:** Scratches indicate **mechanical handling abrasions**:
1. Misaligned vacuum robotic transfer arms or end-effector tweezers scraping across wafer surfaces.
2. Wafer slippage inside Front Opening Unified Pods (FOUP) or transport cassettes.
3. Agglomerated large abrasive particles trapped between the polishing pad and wafer during CMP.

#### Q10: What are the key evaluation metrics used and why?
**A:** 
- **Macro F1-Score:** The unweighted mean of F1-scores across all 9 classes, ensuring minority classes are evaluated with equal weight.
- **Confusion Matrix:** Identifies specific inter-class confusions (e.g., distinguishing `Edge-Loc` from `Loc`).
- **Test Categorical Accuracy:** Overall classification performance on held-out stratified test samples.
"# wafer-defect-detection-cnn" 
