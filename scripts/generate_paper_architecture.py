"""Generate a research-paper-quality Overall Architecture diagram modeled on the
visual structure of EndoSmoke-Net for:

"Multimodal Jamun Crop Disease Detection Using IoT Sensor Data and Computer Vision"
(plus strictly decoupled Smart Drip Irrigation control module).

All layers, dimensions, preprocessing steps, mathematical equations, datasets,
models, and performance metrics are strictly verified from the actual workspace code
and saved outputs—zero fabricated fusion or unimplemented metrics.

Outputs:
- Project/reports/paper_overall_architecture.png (>= 4K landscape 16:9)
- Project/reports/paper_overall_architecture.svg (editable vector SVG)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

# 16:9 high-resolution research figure (25.6 x 14.4 in @ 300 DPI = 7680 x 4320 px)
FIG_W, FIG_H = 25.6, 14.4
YX_RATIO = FIG_W / FIG_H  # Scale Y vs X so circles render geometrically circular

# Academic paper color system aligned to user specification
C = {
    "bg": "#FFFFFF",
    "panel_edge": "#64748B",
    "panel_bg": "#FFFFFF",
    "subpanel_bg": "#F8FAFC",
    "navy": "#1E3A5F",
    "navy_text": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#334155",
    "subtle": "#64748B",
    # Light green: preprocessing & validation
    "green_fill": "#E8F8EC",
    "green_edge": "#15803D",
    # Light blue: neural network components & ML classifiers
    "blue_fill": "#E6F0FE",
    "blue_deep": "#BFDBFE",
    "blue_dark": "#1D4ED8",
    "blue_edge": "#2563EB",
    # Light purple: feature extraction & intermediate representations
    "purple_fill": "#F1EAFF",
    "purple_edge": "#6D28D9",
    # Soft pink: loss functions, bottlenecks & decoupling notice
    "pink_fill": "#FCE8F3",
    "pink_edge": "#BE185D",
    # Warm ivory/amber: final predictions & outputs
    "amber_fill": "#FEF3C7",
    "amber_edge": "#B45309",
    # Dark slate arrows
    "arrow": "#1E293B",
}


def rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    edge: str,
    fill: str,
    lw: float = 1.5,
    radius: float = 0.75,
    ls: str = "-",
    zorder: int = 2,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edge,
        facecolor=fill,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def navy_header_pill(ax, cx: float, cy: float, text: str, w: float, h: float = 3.2, fontsize: float = 11.5):
    rounded_box(
        ax,
        cx - w / 2,
        cy - h / 2,
        w,
        h,
        edge=C["navy"],
        fill=C["navy"],
        lw=1.0,
        radius=0.8,
        zorder=8,
    )
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=C["navy_text"],
        zorder=9,
    )


def arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = C["arrow"],
    lw: float = 1.55,
    ls: str = "-",
    rad: float = 0.0,
    style: str = "-|>",
    zorder: int = 6,
):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=12,
        linewidth=lw,
        color=color,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_thumbnail(ax, img_path: Path, cx: float, cy: float, box_w: float, box_h: float, zoom: float = 0.068):
    """Embed a real crop-resized Jamun leaf thumbnail cleanly with rounded frame."""
    rounded_box(ax, cx - box_w / 2, cy - box_h / 2, box_w, box_h, edge=C["muted"], fill="#FFFFFF", lw=1.2, radius=0.45, zorder=3)
    if img_path.exists():
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            # Center-aspect crop to clean square-ish preview for scientific figure clarity
            w_orig, h_orig = im_rgb.size
            side = min(w_orig, int(h_orig * 1.15))
            left = (w_orig - side) // 2
            top = (h_orig - h_orig) // 2
            crop = im_rgb.crop((left, 0, left + side, h_orig)).resize((220, 150), Image.Resampling.BILINEAR)
            arr = np.asarray(crop)
        ab = AnnotationBbox(OffsetImage(arr, zoom=zoom), (cx, cy), frameon=False, zorder=4)
        ax.add_artist(ab)


def draw_3d_conv_block(ax, x: float, cy: float, w: float, h: float, channels: str, spatial: str, fill=C["blue_deep"], edge=C["blue_edge"]):
    """Draw a clean pseudo-3D neural feature-map block inspired by EndoSmoke-Net's U-Net blocks."""
    dx, dy = 0.42, 0.55
    y = cy - h / 2
    # Back depth face
    rounded_box(ax, x + dx, y + dy, w, h, edge=edge, fill="#DBEAFE", lw=1.0, radius=0.22, zorder=3)
    # Front face
    rounded_box(ax, x, y, w, h, edge=edge, fill=fill, lw=1.35, radius=0.22, zorder=4)
    ax.text(x + w / 2, y + h + dy + 0.85, channels, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(x + w / 2, y - 0.65, spatial, ha="center", va="top", fontsize=6.7, color=C["muted"], zorder=5)


def badge_circle(ax, cx: float, cy: float, text: str, edge: str, fill: str, rx: float = 0.82, fontsize: float = 7.4):
    ry = rx * YX_RATIO
    ell = Ellipse((cx, cy), width=2 * rx, height=2 * ry, edgecolor=edge, facecolor=fill, lw=1.25, zorder=5)
    ax.add_patch(ell)
    ax.text(cx, cy - 0.04, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=edge, zorder=6)


def build_architecture():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=300)
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    anth_img = WORKSPACE_ROOT / "Anthracnose" / "Anthracnose" / "20230313_181117.jpg"
    healthy_img = WORKSPACE_ROOT / "Healthy" / "Healthy" / "20230313_180333.jpg"

    # =========================================================================
    # PANEL 1 (TOP): OVERALL ARCHITECTURE
    # =========================================================================
    rounded_box(ax, 1.0, 42.2, 98.0, 53.6, edge=C["panel_edge"], fill=C["panel_bg"], lw=1.6, radius=1.1, zorder=1)
    navy_header_pill(
        ax,
        50.0,
        95.8,
        "Multimodal Jamun Crop Disease Detection Using IoT Sensors & Vision: Overall Architecture",
        w=58.0,
        h=3.3,
        fontsize=12.0,
    )

    # -------------------------------------------------------------------------
    # TRACK A: COMPUTER VISION DISEASE CLASSIFICATION PIPELINE (TOP TRACK)
    # -------------------------------------------------------------------------
    track_a_y = 80.5
    ax.text(2.1, 92.4, "A. Computer Vision Disease Classification Pipeline (Deployed Active Model: HF_MobileNetV2)", fontsize=8.8, fontweight="bold", color=C["navy"])

    # A1: Leaf Image Input
    draw_thumbnail(ax, anth_img, 5.4, 82.0, 6.6, 8.2, zoom=0.31)
    ax.text(5.4, 76.7, "Jamun Leaf Image", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C["ink"])
    ax.text(5.4, 74.6, r"$I \in \mathbb{R}^{H\times W\times 3}$" + "\n4,195 RGB (4624×2084)", ha="center", va="top", fontsize=7.0, color=C["muted"])

    arrow(ax, 8.8, 82.0, 11.4, 82.0)

    # A2: Image Preprocessing (Light Green)
    rounded_box(ax, 11.5, 74.8, 12.0, 14.5, edge=C["green_edge"], fill=C["green_fill"], lw=1.5, radius=0.6, zorder=3)
    ax.text(17.5, 87.7, "Image Preprocessing", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["green_edge"], zorder=4)
    ax.text(
        17.5,
        81.0,
        "• Bilinear resize 224×224\n"
        "• Memmap cache (631 MB)\n"
        r"• Normalize $\tilde{I} = \frac{I/255 - \mu}{\sigma}$" + "\n"
        "• Train-only H/V flips\n"
        "• Inference: AutoImageProcessor",
        ha="center",
        va="center",
        fontsize=6.9,
        linespacing=1.42,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 23.6, 81.2, 26.85, 81.2)

    # A3: HF_MobileNetV2 Architecture Box (Light Blue container)
    rounded_box(ax, 25.7, 71.0, 44.8, 20.6, edge=C["blue_edge"], fill="#F0F7FF", lw=1.6, radius=0.85, zorder=2)
    ax.text(
        48.1,
        90.0,
        "HF_MobileNetV2 (models/hf_mobilenetv2_jamun · 2.23M Params · ReLU6, expand=6)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=C["blue_dark"],
        zorder=4,
    )

    # Layer stages verified directly from Hugging Face forward pass
    stages = [
        (27.0, 1.85, 9.6, "16", "112²", "#DBEAFE"),
        (30.0, 1.85, 8.2, "24", "56²", "#DBEAFE"),
        (33.0, 1.95, 6.9, "32", "28²", "#BFDBFE"),
        (36.1, 2.05, 5.7, "64", "14²", "#BFDBFE"),
        (39.3, 2.15, 5.7, "96", "14²", "#93C5FD"),
        (42.6, 2.25, 4.5, "160", "7²", "#93C5FD"),
        (46.0, 2.35, 4.5, "320", "7²", "#60A5FA"),
        (49.5, 2.65, 5.8, "1280", "7²", "#93C5FD"),
    ]
    cy_blk = 81.2
    for idx, (bx, bw, bh, ch, sp, bcol) in enumerate(stages):
        draw_3d_conv_block(ax, bx, cy_blk, bw, bh, ch, sp, fill=bcol, edge=C["blue_edge"])
        if idx < len(stages) - 1:
            nx = stages[idx + 1][0]
            ax.plot([bx + bw + 0.42, nx], [cy_blk, cy_blk], color=C["blue_dark"], lw=1.0, zorder=3)

    ax.text(
        39.5,
        73.1,
        "conv_stem(3→16) → 16 Inverted Residual Bottlenecks (DW-Sep Conv) → conv_1x1(320→1280)",
        ha="center",
        va="center",
        fontsize=6.9,
        style="italic",
        color=C["muted"],
        zorder=4,
    )

    # GAP feature extraction block (Light Purple) inside HF_MobileNetV2
    arrow(ax, 52.55, cy_blk, 54.0, cy_blk, color=C["purple_edge"], lw=1.35)
    rounded_box(ax, 54.1, 76.2, 6.2, 10.0, edge=C["purple_edge"], fill=C["purple_fill"], lw=1.4, radius=0.45, zorder=4)
    ax.text(
        57.2,
        81.2,
        "GAP\n" + r"$\mathbf{f}_{vis} \in \mathbb{R}^{1280}$" + "\n(7×7→1×1)",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=C["purple_edge"],
        zorder=5,
    )

    # Classifier Head (Soft Pink Dropout bottleneck + Linear 1280->3)
    arrow(ax, 60.4, cy_blk, 61.9, cy_blk, color=C["pink_edge"], lw=1.35)
    rounded_box(ax, 62.0, 76.2, 7.6, 10.0, edge=C["pink_edge"], fill=C["pink_fill"], lw=1.4, radius=0.45, zorder=4)
    ax.text(
        65.8,
        81.2,
        "Classifier Head\nDropout(0.8)\nLinear(1280→3)\n" + r"logits $\mathbf{z}_v \in \mathbb{R}^3$",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=C["pink_edge"],
        zorder=5,
    )

    arrow(ax, 69.7, 81.2, 72.6, 81.2)

    # A4: Softmax Probability Estimation (Light Purple)
    rounded_box(ax, 72.7, 76.0, 8.6, 12.0, edge=C["purple_edge"], fill=C["purple_fill"], lw=1.45, radius=0.55, zorder=3)
    ax.text(77.0, 86.2, "Softmax", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C["purple_edge"], zorder=4)
    ax.text(
        77.0,
        80.6,
        r"$\hat{\mathbf{p}}_v = \mathrm{softmax}(\mathbf{z}_v)$" + "\n" + r"$\hat{y}_v = \arg\max_c\,\hat{p}_{v,c}$" + "\n3 Probabilities",
        ha="center",
        va="center",
        fontsize=7.0,
        linespacing=1.45,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 81.4, 82.0, 83.2, 82.0)

    # A5: Final Disease Output + Verified Metrics Badge (Amber/Ivory)
    rounded_box(ax, 83.3, 71.0, 14.5, 20.6, edge=C["amber_edge"], fill=C["amber_fill"], lw=1.55, radius=0.65, zorder=3)
    ax.text(90.55, 89.8, "Vision Prediction & Metrics", ha="center", va="center", fontsize=8.1, fontweight="bold", color=C["amber_edge"], zorder=4)
    ax.text(
        90.55,
        85.3,
        "Classes: Healthy | Leaf Spot | Anthracnose\n(Verified Held-Out Test, N = 839)",
        ha="center",
        va="center",
        fontsize=6.7,
        color=C["ink"],
        linespacing=1.35,
        zorder=4,
    )
    rounded_box(ax, 84.0, 72.0, 13.1, 10.6, edge=C["amber_edge"], fill="#FFFFFF", lw=1.0, radius=0.4, zorder=4)
    ax.text(
        90.55,
        77.3,
        "Accuracy:      94.16%\n"
        "Macro Prec.:   0.9265\n"
        "Macro Recall:  0.9532\n"
        "Macro F1:      0.9388\n"
        "Weighted F1:   0.9418\n"
        "Macro ROC-AUC: 0.9930",
        ha="center",
        va="center",
        fontsize=6.9,
        fontfamily="monospace",
        fontweight="bold",
        linespacing=1.32,
        color=C["ink"],
        zorder=5,
    )

    # -------------------------------------------------------------------------
    # DECOUPLING BARRIER (Scientific Accuracy Check)
    # -------------------------------------------------------------------------
    ax.plot([2.2, 97.8], [68.4, 68.4], color=C["pink_edge"], lw=1.1, ls="--", zorder=2)
    rounded_box(ax, 18.0, 66.7, 64.0, 3.3, edge=C["pink_edge"], fill=C["pink_fill"], lw=1.2, ls="--", radius=0.45, zorder=4)
    ax.text(
        50.0,
        68.35,
        "STRICT MODALITY SEPARATION: Leaf images & ~30-min sensor logs are unpaired — No active multimodal fusion at inference (Hybrid MLP-CNN in src/model.py is untrained)",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=C["pink_edge"],
        zorder=5,
    )

    # -------------------------------------------------------------------------
    # TRACK B1: IOT SENSOR DISEASE ML PIPELINE (EVALUATED IN WORKSPACE)
    # -------------------------------------------------------------------------
    ax.text(2.1, 64.6, "B. IoT Sensor Machine Learning Pipeline (Trained & Evaluated Models) & Separate Irrigation Control Workflow", fontsize=8.8, fontweight="bold", color=C["navy"])

    # Shared IoT Dataset Box spanning B1 & B2 feed
    rounded_box(ax, 2.1, 47.4, 13.4, 15.6, edge=C["muted"], fill="#F8FAFC", lw=1.45, radius=0.55, zorder=3)
    ax.text(8.8, 61.2, "IoT Sensor Dataset", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(
        8.8,
        54.0,
        "hybrid_17_vwc_inf_zero.csv\n"
        "6,216 rows (~30 min, 165 dates)\n"
        "• AT: Ambient Temp (°C)\n"
        "• AH: Ambient Humidity (%)\n"
        "• LWD: Leaf Wetness (hr)\n"
        "• ST: Soil Temp (°C)\n"
        "• SM: Soil Moisture (VWC %)\n"
        "• SM_Sensor (raw probe count)",
        ha="center",
        va="center",
        fontsize=6.6,
        linespacing=1.34,
        color=C["ink"],
        zorder=4,
    )

    # Arrow from Dataset -> B1 Sensor Preprocessing
    arrow(ax, 15.6, 58.8, 18.0, 58.8)

    # B1.1 Sensor Preprocessing & FE (Light Green)
    rounded_box(ax, 18.1, 54.4, 21.8, 8.8, edge=C["green_edge"], fill=C["green_fill"], lw=1.4, radius=0.5, zorder=3)
    ax.text(29.0, 61.9, "Sensor Preprocessing & Feature Eng.", ha="center", va="center", fontsize=7.9, fontweight="bold", color=C["green_edge"], zorder=4)
    ax.text(
        29.0,
        57.8,
        "• Multi-label split: 6,216 → 7,022 rows · Strat. 64/16/20\n"
        "• Train-only StandardScaler → " + r"$\mathbf{x}_s \in \mathbb{R}^5$" + "\n"
        "• Ablation FE (+6): Tetens VPD, ΔT, AH·ln(1+LWD), sin/cos Hour",
        ha="center",
        va="center",
        fontsize=6.65,
        linespacing=1.35,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 40.0, 58.8, 42.1, 58.8)

    # B1.2 Implemented Sensor ML & DL Classifiers (Light Blue)
    rounded_box(ax, 42.2, 54.4, 34.4, 8.8, edge=C["blue_edge"], fill=C["blue_fill"], lw=1.45, radius=0.5, zorder=3)
    ax.text(59.4, 61.9, "Implemented Sensor Models (Trained on N=4,493, Evaluated on Test N=1,405)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C["blue_dark"], zorder=4)
    sensor_cards = [
        (43.0, 7.8, "MLP (Best)", "5→8→16→32→8→3\n84.13% | 0.950 AUC"),
        (51.4, 7.6, "GRU & LSTM", "RNN(32→16)→8→3\n83.35% / 82.56%"),
        (59.6, 7.4, "FFNN", "Dense(16→8→3)\n82.21% | 0.938 AUC"),
        (67.6, 8.2, "SVM & LogReg", "RBF(C=1): 82.92%\nLogReg: 61.21%"),
    ]
    for sx, sw, stitle, sbody in sensor_cards:
        rounded_box(ax, sx, 55.0, sw, 5.6, edge=C["blue_edge"], fill="#FFFFFF", lw=0.95, radius=0.35, zorder=4)
        ax.text(sx + sw / 2, 59.5, stitle, ha="center", va="center", fontsize=6.75, fontweight="bold", color=C["blue_dark"], zorder=5)
        ax.text(sx + sw / 2, 57.0, sbody, ha="center", va="center", fontsize=6.2, linespacing=1.28, color=C["ink"], zorder=5)

    arrow(ax, 76.7, 58.8, 78.7, 58.8)

    # B1.3 Sensor Output & Leakage Audit (Amber/Ivory)
    rounded_box(ax, 78.8, 54.4, 19.0, 8.8, edge=C["amber_edge"], fill=C["amber_fill"], lw=1.4, radius=0.5, zorder=3)
    ax.text(88.3, 61.8, "Sensor Output & Audit", ha="center", va="center", fontsize=7.9, fontweight="bold", color=C["amber_edge"], zorder=4)
    ax.text(
        88.3,
        57.8,
        r"3-class $\hat{\mathbf{p}}_s$ (Leaf Spot / Anth / Healthy)" + "\n"
        "• MLP Macro F1: 0.7416 (Weighted F1: 0.8379)\n"
        "• Date-Group Split drops MLP 84.1%→79.6%",
        ha="center",
        va="center",
        fontsize=6.6,
        linespacing=1.35,
        color=C["ink"],
        zorder=4,
    )

    # -------------------------------------------------------------------------
    # TRACK B2: SEPARATE SMART DRIP IRRIGATION WORKFLOW (ACTIVE)
    # -------------------------------------------------------------------------
    # Fork arrow from IoT Dataset Soil_Moisture & Raw Probe -> Validator
    arrow(ax, 15.6, 50.1, 18.0, 50.1, color=C["green_edge"], ls="--")

    rounded_box(ax, 18.1, 46.8, 21.8, 6.5, edge=C["green_edge"], fill=C["green_fill"], lw=1.35, radius=0.45, zorder=3)
    ax.text(29.0, 52.0, "C. Irrigation SensorValidator (SM Only)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C["green_edge"], zorder=4)
    ax.text(
        29.0,
        49.0,
        "4,465 valid VWC [3.88%–40.24%]; rejects 1,751 faults\n"
        "(raw=0 → 91.11% spike) → forces fail-safe OFF",
        ha="center",
        va="center",
        fontsize=6.55,
        linespacing=1.32,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 40.0, 50.1, 42.1, 50.1, color=C["purple_edge"], ls="--")

    rounded_box(ax, 42.2, 46.8, 34.4, 6.5, edge=C["purple_edge"], fill=C["purple_fill"], lw=1.35, radius=0.45, zorder=3)
    ax.text(59.4, 52.0, "MeanMaxIrrigationController (Zero Disease Coupling)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C["purple_edge"], zorder=4)
    ax.text(
        59.4,
        49.0,
        r"Stateful Hysteresis:  $S(t) \leq M$ (11.69%) $\Rightarrow$ ON  |  $M < S(t) < X \Rightarrow P(t{-}1)$  |  $S(t) \geq X$ (23.10%) $\Rightarrow$ OFF",
        ha="center",
        va="center",
        fontsize=6.7,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 76.7, 50.1, 78.7, 50.1, color=C["amber_edge"], ls="--")

    rounded_box(ax, 78.8, 46.8, 19.0, 6.5, edge=C["amber_edge"], fill=C["amber_fill"], lw=1.35, radius=0.45, zorder=3)
    ax.text(88.3, 52.0, "PumpSimulator & ESP32 UI", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C["amber_edge"], zorder=4)
    ax.text(
        88.3,
        49.0,
        "6 episodes (6 normal, 0 fault) · 861.8h active\n"
        "Streamlit dashboard & ESP32 GPIO ready",
        ha="center",
        va="center",
        fontsize=6.55,
        linespacing=1.32,
        color=C["ink"],
        zorder=4,
    )

    # Bottom Inline Legend inside Top Overall Architecture Panel (matching EndoSmoke-Net)
    leg_items = [
        (8.0, C["green_fill"], C["green_edge"], "Preprocessing / Validation"),
        (24.8, C["blue_fill"], C["blue_edge"], "Neural / ML Model Blocks"),
        (41.2, C["purple_fill"], C["purple_edge"], "Features / Softmax / Hysteresis"),
        (59.6, C["pink_fill"], C["pink_edge"], "Bottleneck / Loss / Decoupling"),
        (77.4, C["amber_fill"], C["amber_edge"], "Prediction / Actuation Output"),
    ]
    for lx, lf, le, ll in leg_items:
        rounded_box(ax, lx, 43.3, 2.0, 1.5, edge=le, fill=lf, lw=1.2, radius=0.25, zorder=4)
        ax.text(lx + 2.4, 44.05, ll, ha="left", va="center", fontsize=7.3, color=C["ink"], zorder=4)

    # =========================================================================
    # PANEL 2 (MIDDLE LEFT): (a) TRAINING PIPELINE
    # =========================================================================
    rounded_box(ax, 1.0, 14.8, 48.2, 24.8, edge=C["panel_edge"], fill=C["panel_bg"], lw=1.55, radius=1.0, zorder=1)
    navy_header_pill(ax, 25.1, 39.6, "(a) Training Pipeline", w=18.5, h=3.0, fontsize=10.8)

    # Row 1 inside (a): Vision HF_MobileNetV2 Fine-Tuning (train_hf_mobilenetv2.py)
    ax.text(2.2, 36.7, "Vision Training (train_hf_mobilenetv2.py)", fontsize=8.0, fontweight="bold", color=C["navy"])

    draw_thumbnail(ax, anth_img, 4.8, 31.6, 4.4, 5.2, zoom=0.20)
    ax.text(4.8, 28.4, "Train/Val (2,684/672)\n224×224 Memmap", ha="center", va="top", fontsize=6.4, color=C["muted"])

    arrow(ax, 7.1, 31.6, 8.8, 31.6)

    rounded_box(ax, 8.9, 27.6, 8.8, 7.9, edge=C["green_edge"], fill=C["green_fill"], lw=1.3, radius=0.45, zorder=3)
    ax.text(
        13.3,
        31.55,
        "Train-Only Aug\n"
        "H-flip (p=0.5)\n"
        "V-flip (p=0.3)\n"
        r"$(I/255-\mu)/\sigma$",
        ha="center",
        va="center",
        fontsize=6.55,
        linespacing=1.35,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 17.8, 31.6, 19.3, 31.6)

    rounded_box(ax, 19.4, 27.6, 11.4, 7.9, edge=C["blue_edge"], fill=C["blue_fill"], lw=1.3, radius=0.45, zorder=3)
    ax.text(
        25.1,
        31.55,
        "2-Stage Fine-Tuning\n"
        "S1: Head 5 ep (AdamW 1e-3)\n"
        "S2: Full 6 ep (5e-5, Cosine)\n"
        "Save best val_loss weights",
        ha="center",
        va="center",
        fontsize=6.5,
        linespacing=1.35,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 30.9, 31.6, 32.4, 31.6)

    rounded_box(ax, 32.5, 27.6, 10.2, 7.9, edge=C["pink_edge"], fill=C["pink_fill"], lw=1.3, radius=0.45, zorder=3)
    ax.text(37.6, 34.25, "Weighted CE Loss", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C["pink_edge"], zorder=4)
    ax.text(
        37.6,
        30.3,
        r"$\mathcal{L}_{CE} = -\sum_c w_c\, y_c \log \hat{p}_c$" + "\n"
        + r"$w_c = [2.13,\ 0.59,\ 1.22]$",
        ha="center",
        va="center",
        fontsize=6.5,
        linespacing=1.55,
        color=C["pink_edge"],
        zorder=4,
    )

    arrow(ax, 42.8, 31.6, 44.1, 31.6)
    rounded_box(ax, 44.2, 27.9, 4.2, 7.3, edge=C["amber_edge"], fill=C["amber_fill"], lw=1.2, radius=0.4, zorder=3)
    ax.text(46.3, 31.55, "Saved\nHF Model\n94.16%\n(N=839)", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C["amber_edge"], zorder=4)

    # Row 2 inside (a): Sensor ML Training (main.py / src/train.py)
    ax.plot([2.2, 48.2], [25.6, 25.6], color="#CBD5E1", lw=0.9, ls=":")
    ax.text(2.2, 24.2, "Sensor ML Training (main.py / src/train.py)", fontsize=8.0, fontweight="bold", color=C["navy"])

    rounded_box(ax, 2.2, 16.0, 9.2, 7.1, edge=C["muted"], fill="#F8FAFC", lw=1.2, radius=0.4, zorder=3)
    ax.text(6.8, 19.55, "Sensor CSV\n7,022 Expanded\n(4,493 Tr / 1,124 Va)\n3 Labels (0,1,2)", ha="center", va="center", fontsize=6.45, linespacing=1.32, color=C["ink"], zorder=4)

    arrow(ax, 11.5, 19.55, 13.0, 19.55)

    rounded_box(ax, 13.1, 16.0, 10.6, 7.1, edge=C["green_edge"], fill=C["green_fill"], lw=1.3, radius=0.4, zorder=3)
    ax.text(
        18.4,
        19.55,
        "Train-Fit Scaler\n"
        r"$z = (x - \mu_{tr}) / \sigma_{tr}$" + "\n"
        "Date-Group Audit\n"
        "& +6 FE Study",
        ha="center",
        va="center",
        fontsize=6.45,
        linespacing=1.32,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 23.8, 19.55, 25.3, 19.55)

    rounded_box(ax, 25.4, 16.0, 13.6, 7.1, edge=C["blue_edge"], fill=C["blue_fill"], lw=1.3, radius=0.4, zorder=3)
    ax.text(
        32.2,
        19.55,
        "6 Sensor Classifiers\n"
        "NN (MLP, GRU, LSTM, FFNN): CCE + Adam\n"
        "EarlyStopping + ReduceLROnPlateau\n"
        "SVM & LogReg: Balanced Class Weights",
        ha="center",
        va="center",
        fontsize=6.35,
        linespacing=1.32,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 39.1, 19.55, 40.5, 19.55)

    rounded_box(ax, 40.6, 16.0, 7.8, 7.1, edge=C["amber_edge"], fill=C["amber_fill"], lw=1.2, radius=0.4, zorder=3)
    ax.text(
        44.5,
        19.55,
        "Saved Baselines\n.keras & .joblib\nEval N=1,405\n(MLP: 84.13%)",
        ha="center",
        va="center",
        fontsize=6.35,
        fontweight="bold",
        linespacing=1.32,
        color=C["amber_edge"],
        zorder=4,
    )

    # =========================================================================
    # PANEL 3 (MIDDLE RIGHT): (b) INFERENCE PIPELINE
    # =========================================================================
    rounded_box(ax, 50.8, 14.8, 48.2, 24.8, edge=C["panel_edge"], fill=C["panel_bg"], lw=1.55, radius=1.0, zorder=1)
    navy_header_pill(ax, 74.9, 39.6, "(b) Inference Pipeline", w=18.5, h=3.0, fontsize=10.8)

    # Row 1 inside (b): Active Disease Inference (Streamlit App + predict.py CLI)
    ax.text(52.0, 36.7, "Active Leaf Disease Inference (dashboard/disease_detection.py · predict.py CLI)", fontsize=8.0, fontweight="bold", color=C["navy"])

    draw_thumbnail(ax, healthy_img, 54.6, 31.6, 4.4, 5.2, zoom=0.20)
    ax.text(54.6, 28.4, "New Leaf Image\nJPG/PNG <=15 MB", ha="center", va="top", fontsize=6.4, color=C["muted"])

    arrow(ax, 56.9, 31.6, 58.6, 31.6)

    rounded_box(ax, 58.7, 27.6, 10.6, 7.9, edge=C["green_edge"], fill=C["green_fill"], lw=1.3, radius=0.45, zorder=3)
    ax.text(
        64.0,
        31.55,
        "Runtime Preprocess\n"
        "In-memory PIL verify\n"
        "AutoImageProcessor:\n"
        "resize 256, crop 224\n"
        "norm [-1, 1] (no aug)",
        ha="center",
        va="center",
        fontsize=6.4,
        linespacing=1.3,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 69.4, 31.6, 70.9, 31.6)

    rounded_box(ax, 71.0, 27.6, 10.2, 7.9, edge=C["blue_edge"], fill=C["blue_fill"], lw=1.3, radius=0.45, zorder=3)
    ax.text(
        76.1,
        31.55,
        "HF_MobileNetV2\n"
        "@st.cache_resource\n"
        "model.eval()\n"
        "torch.no_grad()\n"
        "Logits → Softmax",
        ha="center",
        va="center",
        fontsize=6.5,
        linespacing=1.32,
        color=C["ink"],
        zorder=4,
    )

    arrow(ax, 81.3, 31.6, 82.8, 31.6)

    rounded_box(ax, 82.9, 27.6, 14.9, 7.9, edge=C["amber_edge"], fill=C["amber_fill"], lw=1.3, radius=0.45, zorder=3)
    ax.text(
        90.35,
        31.55,
        "Diagnostic Output\n"
        "Predicted Class (H / LS / A)\n"
        "Confidence % Breakdown\n"
        "Prob Chart + .txt/.json Export",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        linespacing=1.35,
        color=C["amber_edge"],
        zorder=4,
    )

    # Row 2 inside (b): Independent Smart Irrigation Replay + Offline Sensor Inference Note
    ax.plot([52.0, 97.8], [25.6, 25.6], color="#CBD5E1", lw=0.9, ls=":")
    ax.text(52.0, 24.2, "Independent Irrigation Control Loop (dashboard/irrigation_app.py) — Disease Predictions Never Trigger Pump", fontsize=7.6, fontweight="bold", color=C["navy"])

    rounded_box(ax, 52.0, 16.0, 10.4, 7.1, edge=C["muted"], fill="#F8FAFC", lw=1.2, radius=0.4, zorder=3)
    ax.text(57.2, 19.55, "Telemetry Step t\nSoil_Moisture S(t)\nRaw Probe raw(t)\n(Chronological)", ha="center", va="center", fontsize=6.4, linespacing=1.32, color=C["ink"], zorder=4)

    arrow(ax, 62.5, 19.55, 64.0, 19.55)

    rounded_box(ax, 64.1, 16.0, 10.5, 7.1, edge=C["green_edge"], fill=C["green_fill"], lw=1.3, radius=0.4, zorder=3)
    ax.text(69.35, 19.55, "SensorValidator\nraw>0 & SM∈[0,60]\nElse SENSOR_FAULT\n→ Force OFF", ha="center", va="center", fontsize=6.4, linespacing=1.32, color=C["ink"], zorder=4)

    arrow(ax, 74.7, 19.55, 76.2, 19.55)

    rounded_box(ax, 76.3, 16.0, 10.9, 7.1, edge=C["purple_edge"], fill=C["purple_fill"], lw=1.3, radius=0.4, zorder=3)
    ax.text(81.75, 19.55, "Hysteresis State\n<=11.69% → ON\n>=23.10% → OFF\nElse Keep P(t-1)", ha="center", va="center", fontsize=6.4, linespacing=1.32, color=C["purple_edge"], fontweight="bold", zorder=4)

    arrow(ax, 87.3, 19.55, 88.7, 19.55)

    rounded_box(ax, 88.8, 16.0, 9.0, 7.1, edge=C["amber_edge"], fill=C["amber_fill"], lw=1.2, radius=0.4, zorder=3)
    ax.text(93.3, 19.55, "Actuation State\nPump ON / OFF\nValve OPEN/CLOSED\n(ESP32 Ready)", ha="center", va="center", fontsize=6.35, fontweight="bold", linespacing=1.32, color=C["amber_edge"], zorder=4)

    # =========================================================================
    # PANEL 4 (BOTTOM LEFT): NOTATION
    # =========================================================================
    rounded_box(ax, 1.0, 1.4, 48.2, 11.4, edge=C["panel_edge"], fill=C["panel_bg"], lw=1.55, radius=0.9, zorder=1)
    navy_header_pill(ax, 8.2, 12.8, "Notation", w=11.0, h=2.7, fontsize=10.2)

    ax.text(
        2.3,
        10.35,
        r"$I,\ I_{new}$ : input RGB Jamun leaf image ($H\times W\times 3$)" + "\n"
        + r"$\tilde{I}$ : normalized $224\times 224\times 3$ input tensor" + "\n"
        + r"$\mathbf{f}_{vis}$ : 1280-D GAP feature vector (MobileNetV2)" + "\n"
        + r"$\mathbf{z}_v,\ \hat{\mathbf{p}}_v,\ \hat{y}_v$ : logits, Softmax probs & predicted class",
        ha="left",
        va="top",
        fontsize=6.7,
        linespacing=1.42,
        color=C["ink"],
    )
    ax.text(
        25.4,
        10.35,
        r"$\mathbf{x}_s \in \mathbb{R}^5$ : standardized AT, AH, LWD, ST, SM" + "\n"
        + r"$\mathcal{L}_{CE},\ w_c$ : balanced cross-entropy & class weights" + "\n"
        + r"$S(t),\ M,\ X$ : soil VWC (%), Mean (11.69%), Max (23.10%)" + "\n"
        + r"$P(t),\ \mathrm{GAP}$ : Pump state (ON/OFF) · Global Avg Pool",
        ha="left",
        va="top",
        fontsize=6.7,
        linespacing=1.42,
        color=C["ink"],
    )

    # =========================================================================
    # PANEL 5 (BOTTOM RIGHT): KEY OPERATIONS
    # =========================================================================
    rounded_box(ax, 50.8, 1.4, 48.2, 11.4, edge=C["panel_edge"], fill=C["panel_bg"], lw=1.55, radius=0.9, zorder=1)
    navy_header_pill(ax, 59.0, 12.8, "Key Operations", w=13.5, h=2.7, fontsize=10.2)

    badge_circle(ax, 52.8, 9.7, "P", C["green_edge"], C["green_fill"], rx=0.66, fontsize=6.9)
    ax.text(
        54.0,
        9.7,
        "Preprocessing: Memmap 224×224 + flip aug (train) vs. AutoImageProcessor (infer); multi-label sensor split + train StandardScaler & +6 FE.",
        ha="left",
        va="center",
        fontsize=6.45,
        color=C["ink"],
    )

    badge_circle(ax, 52.8, 6.5, "F", C["purple_edge"], C["purple_fill"], rx=0.66, fontsize=6.9)
    ax.text(
        54.0,
        6.5,
        "Feature Extraction & Classification: 16 DW-Sep bottlenecks → 1280-D GAP → Dropout(0.8) + Linear(1280→3) + Softmax (HF_MobileNetV2 94.16%).",
        ha="left",
        va="center",
        fontsize=6.45,
        color=C["ink"],
    )

    badge_circle(ax, 52.8, 3.3, "S", C["amber_edge"], C["amber_fill"], rx=0.66, fontsize=6.9)
    ax.text(
        54.0,
        3.3,
        "Sensor ML & Decoupled Control: 6 tabular/RNN models (MLP 84.13% max); SensorValidator fail-safe + Hysteresis irrigation run independently.",
        ha="left",
        va="center",
        fontsize=6.45,
        color=C["ink"],
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    png_path = REPORTS_DIR / "paper_overall_architecture.png"
    svg_path = REPORTS_DIR / "paper_overall_architecture.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor=C["bg"])
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.18, facecolor=C["bg"])
    plt.close(fig)
    print(f"Saved PNG: {png_path}")
    print(f"Saved SVG: {svg_path}")


if __name__ == "__main__":
    build_architecture()
