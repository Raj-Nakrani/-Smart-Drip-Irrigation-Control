"""Generate a publication-grade system architecture diagram for the updated
Jamun Smart Drip Irrigation & AI Leaf Disease Detection platform.

Outputs:
- Project/reports/system_architecture_implemented.png (high-DPI crisp raster)
- Project/reports/system_architecture_implemented.svg (editable vector SVG)
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_W, FIG_H = 22.0, 12.2
# Coordinate space is 100x100 on FIG_W x FIG_H inches -> y-to-x scale to draw true circles
YX_RATIO = FIG_W / FIG_H

# Color palette matching the clean publication reference diagram
PALETTE = {
    "bg": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#475569",
    "subtle": "#64748B",
    "teal_edge": "#0F766E",
    "teal_fill": "#F0FDFA",
    "teal_head": "#CCFBF1",
    "amber_edge": "#D97706",
    "amber_fill": "#FFF7ED",
    "amber_head": "#FFEDD5",
    "blue_edge": "#2563EB",
    "blue_fill": "#EFF6FF",
    "blue_head": "#DBEAFE",
    "purple_edge": "#6D28D9",
    "purple_fill": "#F5F3FF",
    "purple_head": "#EDE9FE",
    "green_edge": "#15803D",
    "green_fill": "#F0FDF4",
    "green_head": "#DCFCE7",
    "firewall_edge": "#DC2626",
    "firewall_fill": "#FEF2F2",
    "firewall_text": "#991B1B",
}


def draw_rounded_box(
    ax,
    x,
    y,
    w,
    h,
    edge,
    fill,
    lw=1.7,
    radius=0.9,
    linestyle="-",
    zorder=2,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edge,
        facecolor=fill,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_stage_badge(ax, cx, cy, num, label, color="#0F172A"):
    rx = 0.95
    ry = rx * YX_RATIO
    # Estimate text width carefully in 0..100 coordinates (~0.52 units per char at 10.5pt)
    approx_text_w = len(label) * 0.50
    total_w = 2 * rx + 0.65 + approx_text_w
    left_x = cx - total_w / 2
    circ_cx = left_x + rx
    circ = Ellipse(
        (circ_cx, cy),
        width=2 * rx,
        height=2 * ry,
        edgecolor=color,
        facecolor="#FFFFFF",
        linewidth=1.35,
        zorder=5,
    )
    ax.add_patch(circ)
    ax.text(
        circ_cx,
        cy - 0.06,
        str(num),
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=color,
        zorder=6,
    )
    ax.text(
        circ_cx + rx + 0.55,
        cy,
        label,
        ha="left",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color=color,
        zorder=6,
    )


def draw_arrow(ax, x1, y1, x2, y2, color, lw=1.8, style="-|>", rad=0.0, ls="-", zorder=4):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=13,
        linewidth=lw,
        color=color,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_card_title(ax, x, y, w, title, edge, head_fill, subtitle=None):
    header_h = 3.2 if subtitle is None else 4.5
    draw_rounded_box(
        ax,
        x + 0.65,
        y - header_h - 0.55,
        w - 1.3,
        header_h,
        edge=edge,
        fill=head_fill,
        lw=0.9,
        radius=0.55,
        zorder=3,
    )
    if subtitle is None:
        ax.text(
            x + w / 2,
            y - 0.55 - header_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=edge,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y - 1.95,
            title,
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=edge,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y - 3.85,
            subtitle,
            ha="center",
            va="center",
            fontsize=7.6,
            fontfamily="monospace",
            color=PALETTE["muted"],
            zorder=4,
        )
    return y - header_h - 1.4


def draw_lines(ax, x, y_top, lines, line_step=2.55, fontsize=8.4, color=None):
    color = color or PALETTE["ink"]
    for idx, line in enumerate(lines):
        if isinstance(line, tuple):
            text, kw = line
        else:
            text, kw = line, {}
        ax.text(
            x,
            y_top - idx * line_step,
            text,
            ha=kw.get("ha", "left"),
            va="top",
            fontsize=kw.get("fontsize", fontsize),
            fontweight=kw.get("weight", "normal"),
            fontfamily=kw.get("family", "sans-serif"),
            color=kw.get("color", color),
            zorder=4,
        )


def build_diagram():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=220)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # --- Header ---
    ax.text(
        50,
        96.8,
        "Jamun Smart Drip Irrigation & AI Leaf Disease Detection — Implemented System Architecture",
        ha="center",
        va="center",
        fontsize=17.5,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        50,
        94.0,
        "Mean-to-Max Soil Moisture Hysteresis Control (11.69% – 23.10%)  +  Fine-Tuned MobileNetV2 Leaf Diagnostics  →  Unified Streamlit Platform",
        ha="center",
        va="center",
        fontsize=10.3,
        color=PALETTE["muted"],
    )
    ax.text(
        1.5,
        91.0,
        "Project/  ·  Entrypoint: dashboard/irrigation_app.py  ·  Configs: config/irrigation_config.yaml & config/config.yaml",
        ha="left",
        va="center",
        fontsize=8.3,
        style="italic",
        color=PALETTE["subtle"],
    )

    # Top-right Legend Pills
    legend_items = [
        ("Irrigation Path", PALETTE["teal_edge"], PALETTE["teal_fill"]),
        ("Disease Path", PALETTE["amber_edge"], PALETTE["amber_fill"]),
        ("Isolation & State", PALETTE["blue_edge"], PALETTE["blue_fill"]),
        ("Unified Web UI", PALETTE["purple_edge"], PALETTE["purple_fill"]),
        ("Audit & QA", PALETTE["green_edge"], PALETTE["green_fill"]),
    ]
    lx = 55.2
    for label, edge, fill in legend_items:
        draw_rounded_box(ax, lx, 90.05, 1.35, 1.9, edge=edge, fill=fill, lw=1.3, radius=0.35)
        ax.text(lx + 1.75, 91.0, label, ha="left", va="center", fontsize=8.3, color=PALETTE["ink"])
        lx += 8.75

    # --- Stage Column Headers ---
    cols = [
        (1.5, 13.5, 1, "Data Sources"),
        (16.7, 14.8, 2, "Validation & Audit"),
        (33.2, 16.0, 3, "Control & AI Model"),
        (50.9, 15.2, 4, "Engine & CLI"),
        (67.8, 11.2, 5, "Module Firewall"),
        (80.7, 17.8, 6, "Unified Web App"),
    ]
    for cx, cw, num, title in cols:
        draw_stage_badge(ax, cx + cw / 2, 87.3, num, title)

    # =========================================================================
    # TOP ROW: SMART DRIP IRRIGATION PIPELINE (TEAL)
    # =========================================================================
    ty, th = 56.8, 28.0
    # C1 Teal: IoT Sensor Dataset
    x1, w1 = 1.5, 13.5
    draw_rounded_box(ax, x1, ty, w1, th, PALETTE["teal_edge"], PALETTE["teal_fill"])
    y_body = draw_card_title(ax, x1, ty + th, w1, "IoT Soil Dataset", PALETTE["teal_edge"], PALETTE["teal_head"])
    draw_lines(
        ax,
        x1 + 0.9,
        y_body,
        [
            ("hybrid_17_vwc_inf_zero.csv", {"family": "monospace", "fontsize": 7.6, "weight": "bold", "color": PALETTE["teal_edge"]}),
            "6,216 chronological rows",
            "Mar 15 – Sep 20, 2023 (~30m)",
            ("Primary input:", {"weight": "bold"}),
            "• Soil_Moisture (VWC %)",
            ("Hardware diagnostic:", {"weight": "bold"}),
            "• Soil_Moisture_Sensor (raw)",
            ("0 disease coupling", {"weight": "bold", "color": PALETTE["teal_edge"]}),
        ],
        line_step=2.55,
    )

    # C2 Teal: Sensor Validator
    x2, w2 = 16.7, 14.8
    draw_rounded_box(ax, x2, ty, w2, th, PALETTE["teal_edge"], PALETTE["teal_fill"])
    y_body = draw_card_title(
        ax,
        x2,
        ty + th,
        w2,
        "Sensor Validation",
        PALETTE["teal_edge"],
        PALETTE["teal_head"],
        subtitle="sensor_validator.py",
    )
    draw_lines(
        ax,
        x2 + 0.9,
        y_body,
        [
            ("• 4,465 valid (71.8%)", {"weight": "bold"}),
            "  VWC range: 3.88% – 40.24%",
            ("• Rejects 1,751 faults (28.2%)", {"weight": "bold"}),
            "  raw=0 → 91.11% synthetic spike",
            "• 15 neg-humidity rows audited",
            "• Fail-safe override: invalid rows",
            "  force Pump OFF / SENSOR_FAULT",
        ],
        line_step=2.7,
    )

    # C3 Teal: Mean-to-Max Hysteresis Controller
    x3, w3 = 33.2, 16.0
    draw_rounded_box(ax, x3, ty, w3, th, PALETTE["teal_edge"], PALETTE["teal_fill"])
    y_body = draw_card_title(
        ax,
        x3,
        ty + th,
        w3,
        "Mean-to-Max Hysteresis",
        PALETTE["teal_edge"],
        PALETTE["teal_head"],
        subtitle="irrigation_controller.py",
    )
    # Mini decision rule pills inside C3 Teal
    rule_specs = [
        ("ON:    S(t) <= 11.69% (Mean)", "#DCFCE7", "#15803D"),
        ("HOLD:  11.69% < S(t) < 23.10%", "#E0F2FE", "#0369A1"),
        ("OFF:   S(t) >= 23.10% (Max)", "#FEE2E2", "#B91C1C"),
        ("FAULT: Invalid -> Safe OFF", "#FEF3C7", "#B45309"),
    ]
    ry = y_body - 0.1
    for r_txt, r_fill, r_edge in rule_specs:
        draw_rounded_box(ax, x3 + 0.75, ry - 3.3, w3 - 1.5, 3.3, edge=r_edge, fill=r_fill, lw=1.0, radius=0.45, zorder=3)
        ax.text(x3 + 1.15, ry - 1.65, r_txt, ha="left", va="center", fontsize=7.6, fontweight="bold", fontfamily="monospace", color=r_edge, zorder=4)
        ry -= 4.2
    ax.text(
        x3 + w3 / 2,
        ty + 1.85,
        "Stateful P(t) = f(S(t), P(t-1), valid)",
        ha="center",
        va="center",
        fontsize=8.0,
        style="italic",
        color=PALETTE["teal_edge"],
    )

    # C4 Teal: Actuator Abstraction & Replay
    x4, w4 = 50.9, 15.2
    draw_rounded_box(ax, x4, ty, w4, th, PALETTE["teal_edge"], PALETTE["teal_fill"])
    y_body = draw_card_title(
        ax,
        x4,
        ty + th,
        w4,
        "Actuator & Simulation",
        PALETTE["teal_edge"],
        PALETTE["teal_head"],
        subtitle="pump_simulator.py",
    )
    draw_lines(
        ax,
        x4 + 0.9,
        y_body,
        [
            ("AbstractActuatorController", {"family": "monospace", "fontsize": 7.8, "weight": "bold", "color": PALETTE["teal_edge"]}),
            "• Software: PumpSimulator (active)",
            "• Hardware: ESP32 stub (GPIO ready)",
            "• Transition-only CSV/log events",
            "• 120-min outage cap (29 capped)",
            ("Replay: 6 ON / 6 OFF events", {"weight": "bold", "color": PALETTE["teal_edge"]}),
            "  6 normal (>=23.10%) · 0 fault stops",
        ],
        line_step=2.68,
    )

    # Teal Horizontal Arrows (C1->C2->C3->C4->C5)
    for ax_x in [x1 + w1, x2 + w2, x3 + w3, x4 + w4]:
        draw_arrow(ax, ax_x + 0.15, ty + th / 2, ax_x + 1.55, ty + th / 2, PALETTE["teal_edge"])

    # =========================================================================
    # BOTTOM ROW: AI JAMUN LEAF DISEASE DETECTION PIPELINE (AMBER / ORANGE)
    # =========================================================================
    by, bh = 25.0, 28.0

    # C1 Amber: Smartphone Leaf Images
    draw_rounded_box(ax, x1, by, w1, bh, PALETTE["amber_edge"], PALETTE["amber_fill"])
    y_body = draw_card_title(ax, x1, by + bh, w1, "Smartphone Leaf Images", PALETTE["amber_edge"], PALETTE["amber_head"])
    draw_lines(
        ax,
        x1 + 0.9,
        y_body,
        [
            ("4,195 RGB photos", {"weight": "bold"}),
            "Uniform 4624 x 2084 px",
            ("3 Target Classes:", {"weight": "bold"}),
            "• Anthracnose: 2,389 (56.95%)",
            "• Healthy:     1,148 (27.37%)",
            "• Leaf Spot:     658 (15.69%)",
            "0 corrupt files verified",
            ("3.63x class imbalance skew", {"color": PALETTE["amber_edge"], "weight": "bold"}),
        ],
        line_step=2.55,
    )

    # C2 Amber: Audit & Memmap Cache
    draw_rounded_box(ax, x2, by, w2, bh, PALETTE["amber_edge"], PALETTE["amber_fill"])
    y_body = draw_card_title(
        ax,
        x2,
        by + bh,
        w2,
        "Audit & Memmap Cache",
        PALETTE["amber_edge"],
        PALETTE["amber_head"],
        subtitle="data_loader.py · audit",
    )
    draw_lines(
        ax,
        x2 + 0.9,
        y_body,
        [
            "• 224x224x3 uint8 cache (631 MB)",
            ("• Stratified 64 / 16 / 20 (seed=42):", {"weight": "bold"}),
            "  2,684 train / 672 val / 839 test",
            "• 112 SHA-256 dup clusters (224)",
            "• 1 cross-class duplicate label",
            "• 35 dHash<=4 test overlaps →",
            ("  Clean leak-free subset: N=804", {"weight": "bold", "color": PALETTE["amber_edge"]}),
        ],
        line_step=2.7,
    )

    # C3 Amber: Fine-Tuned HF MobileNetV2
    draw_rounded_box(ax, x3, by, w3, bh, PALETTE["amber_edge"], PALETTE["amber_fill"])
    y_body = draw_card_title(
        ax,
        x3,
        by + bh,
        w3,
        "HF MobileNetV2 Model",
        PALETTE["amber_edge"],
        PALETTE["amber_head"],
        subtitle="models/hf_mobilenetv2_jamun",
    )
    draw_lines(
        ax,
        x3 + 0.9,
        y_body,
        [
            ("linkanjarad/mobilenet_v2_1.0_224", {"family": "monospace", "fontsize": 7.0, "weight": "bold", "color": PALETTE["amber_edge"]}),
            "• 2.23M params · 3-class head",
            "• 5 head + 6 FT epochs · Cosine LR",
            "• Balanced CE loss + early stop",
            ("• Preserved untouched after Phase 5", {"weight": "bold", "color": PALETTE["amber_edge"]}),
            "• Candidates B/C/D archived under",
            "  models/experiments/ for comparison",
        ],
        line_step=2.7,
    )

    # C4 Amber: Shared Inference & CLI
    draw_rounded_box(ax, x4, by, w4, bh, PALETTE["amber_edge"], PALETTE["amber_fill"])
    y_body = draw_card_title(
        ax,
        x4,
        by + bh,
        w4,
        "Shared Inference & CLI",
        PALETTE["amber_edge"],
        PALETTE["amber_head"],
        subtitle="disease_inference.py · predict.py",
    )
    draw_lines(
        ax,
        x4 + 0.9,
        y_body,
        [
            ("• In-memory upload validation:", {"weight": "bold"}),
            "  JPG/PNG <= 15 MB, 0 disk writes",
            "• AutoImageProcessor + HF Model",
            "  cached via @st.cache_resource",
            "• CPU / CUDA auto-select + softmax",
            ("• CLI smoke check (predict.py):", {"weight": "bold"}),
            "  Anth 99.5% · Hlth 94.3% · LS 99.6%",
        ],
        line_step=2.68,
    )

    # Amber Horizontal Arrows (C1->C2->C3->C4->C5)
    for ax_x in [x1 + w1, x2 + w2, x3 + w3, x4 + w4]:
        draw_arrow(ax, ax_x + 0.15, by + bh / 2, ax_x + 1.55, by + bh / 2, PALETTE["amber_edge"])

    # =========================================================================
    # COLUMN 5: STRICT MODULE ISOLATION & STATE BUS (TALL BLUE)
    # =========================================================================
    x5, w5 = 67.8, 11.2
    y5, h5 = 25.0, 59.8
    draw_rounded_box(ax, x5, y5, w5, h5, PALETTE["blue_edge"], PALETTE["blue_fill"], lw=1.8)
    y_body = draw_card_title(
        ax,
        x5,
        y5 + h5,
        w5,
        "Isolation & State",
        PALETTE["blue_edge"],
        PALETTE["blue_head"],
        subtitle="zero coupling",
    )

    # Upper Blue Lane (Irrigation State)
    draw_lines(
        ax,
        x5 + w5 / 2,
        y_body + 0.2,
        [
            ("Irrigation Channel", {"ha": "center", "weight": "bold", "color": PALETTE["teal_edge"], "fontsize": 9.0}),
            ("irrigation_config.yaml", {"ha": "center", "family": "monospace", "fontsize": 7.2}),
            ("Thresholds: 11.69% / 23.10%", {"ha": "center", "fontsize": 8.0}),
            ("Cursor index + episode log", {"ha": "center", "fontsize": 8.0}),
            ("Fault-locked manual override", {"ha": "center", "fontsize": 8.0}),
        ],
        line_step=2.9,
    )

    # Center Firewall Pill (Strong visual isolation divider)
    fw_y, fw_h = 51.2, 6.2
    draw_rounded_box(
        ax,
        x5 + 0.65,
        fw_y,
        w5 - 1.3,
        fw_h,
        edge=PALETTE["firewall_edge"],
        fill=PALETTE["firewall_fill"],
        lw=1.4,
        linestyle="--",
        radius=0.6,
        zorder=4,
    )
    ax.text(
        x5 + w5 / 2,
        fw_y + 4.15,
        "STRICT FIREWALL",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["firewall_text"],
        zorder=5,
    )
    ax.text(
        x5 + w5 / 2,
        fw_y + 1.85,
        "Disease outputs NEVER\ncontrol Pump or Valve",
        ha="center",
        va="center",
        fontsize=7.6,
        color=PALETTE["firewall_text"],
        zorder=5,
    )

    # Lower Blue Lane (Disease Vision State)
    draw_lines(
        ax,
        x5 + w5 / 2,
        48.2,
        [
            ("Vision Channel", {"ha": "center", "weight": "bold", "color": PALETTE["amber_edge"], "fontsize": 9.0}),
            ("hf_mobilenetv2_jamun", {"ha": "center", "family": "monospace", "fontsize": 7.3}),
            ("In-memory PIL tensor only", {"ha": "center", "fontsize": 8.0}),
            ("Tab switch auto-pauses", {"ha": "center", "fontsize": 8.0}),
            ("live replay state safely", {"ha": "center", "fontsize": 8.0}),
            ("Verified metrics JSON cache", {"ha": "center", "fontsize": 8.0}),
        ],
        line_step=2.95,
    )

    # Horizontal Isolation Dashed Line across gap C4->C5 and C5->C6 subtly? No, keep C5->C6 dual arrows crisp!
    draw_arrow(ax, x5 + w5 + 0.15, 70.8, x5 + w5 + 1.55, 70.8, PALETTE["teal_edge"])
    draw_arrow(ax, x5 + w5 + 0.15, 39.0, x5 + w5 + 1.55, 39.0, PALETTE["amber_edge"])

    # =========================================================================
    # COLUMN 6: UNIFIED STREAMLIT PLATFORM (TALL PURPLE)
    # =========================================================================
    x6, w6 = 80.7, 17.8
    y6, h6 = 25.0, 59.8
    draw_rounded_box(ax, x6, y6, w6, h6, PALETTE["purple_edge"], PALETTE["purple_fill"], lw=1.8)
    y_body = draw_card_title(
        ax,
        x6,
        y6 + h6,
        w6,
        "Unified Streamlit App",
        PALETTE["purple_edge"],
        PALETTE["purple_head"],
        subtitle="dashboard/irrigation_app.py",
    )

    # Sidebar Navigation Pill inside C6
    nav_y = y_body - 2.6
    draw_rounded_box(ax, x6 + 0.8, nav_y, w6 - 1.6, 3.3, edge=PALETTE["purple_edge"], fill="#FFFFFF", lw=1.1, radius=0.45, zorder=3)
    ax.text(
        x6 + w6 / 2,
        nav_y + 1.65,
        "Sidebar Switch: Smart Irrigation | AI Disease",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["purple_edge"],
        zorder=4,
    )

    # Upper Sub-Card: Smart Drip Irrigation Screen
    irr_y, irr_h = 52.8, 22.0
    draw_rounded_box(ax, x6 + 0.8, irr_y, w6 - 1.6, irr_h, edge=PALETTE["teal_edge"], fill="#FFFFFF", lw=1.3, radius=0.65, zorder=3)
    draw_rounded_box(ax, x6 + 1.25, irr_y + irr_h - 3.6, w6 - 2.5, 3.0, edge=PALETTE["teal_edge"], fill=PALETTE["teal_head"], lw=0.8, radius=0.4, zorder=4)
    ax.text(x6 + w6 / 2, irr_y + irr_h - 2.1, "Smart Drip Irrigation Screen", ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["teal_edge"], zorder=5)
    draw_lines(
        ax,
        x6 + 1.3,
        irr_y + irr_h - 4.7,
        [
            "• Sec A: VWC KPIs, Pump, 11.69%–23.10%",
            "• Sec B: Live 200-step replay & trend",
            "• Sec C: Season histogram & fault audit",
            "• Sec D: 6 completed episodes log",
            "• Sec E/F: Replay & fault-safe override",
        ],
        line_step=3.25,
        fontsize=7.6,
    )

    # Lower Sub-Card: AI Disease Detection Screen
    dis_y, dis_h = 26.6, 24.4
    draw_rounded_box(ax, x6 + 0.8, dis_y, w6 - 1.6, dis_h, edge=PALETTE["amber_edge"], fill="#FFFFFF", lw=1.3, radius=0.65, zorder=3)
    draw_rounded_box(ax, x6 + 1.25, dis_y + dis_h - 3.6, w6 - 2.5, 3.0, edge=PALETTE["amber_edge"], fill=PALETTE["amber_head"], lw=0.8, radius=0.4, zorder=4)
    ax.text(x6 + w6 / 2, dis_y + dis_h - 2.1, "AI Disease Detection Screen", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["amber_edge"], zorder=5)
    draw_lines(
        ax,
        x6 + 1.3,
        dis_y + dis_h - 4.7,
        [
            ("module: dashboard/disease_detection.py", {"family": "monospace", "fontsize": 6.8, "color": PALETTE["muted"]}),
            "• Upload leaf photo (JPG/PNG) & preview",
            "• Explicit 'Analyze Leaf Image' trigger",
            "• 3-class result (Healthy/LS/Anth)",
            "• prob_df table + bar visualization",
            "• Export .txt / .json + N=839 metrics",
        ],
        line_step=3.0,
        fontsize=7.6,
    )

    # Vertical arrow down from Col 6 to Stage 7
    draw_arrow(ax, x6 + w6 / 2, y6 - 0.15, x6 + w6 / 2, 19.3, PALETTE["purple_edge"], lw=1.9)
    ax.text(
        x6 + w6 / 2 + 0.6,
        22.1,
        "outputs & logs → QA",
        ha="left",
        va="center",
        fontsize=8.0,
        style="italic",
        color=PALETTE["muted"],
    )

    # =========================================================================
    # BOTTOM ROW (STAGE 7): EVALUATION, EXPERIMENTS & VERIFICATION (GREEN)
    # =========================================================================
    draw_stage_badge(
        ax,
        17.3,
        21.6,
        7,
        "Evaluation, Controlled Experiments, Diagnostics & Verification",
    )

    gy, gh = 2.6, 16.5
    g_boxes = [
        (
            1.5,
            23.0,
            "Irrigation Simulation Results",
            [
                "• Historical replay: 6 episodes logged",
                "• 6 normal stops (>= 23.10% target)",
                "• 0 fault stops during active cycles",
                "• 861.84 hrs active (18 gaps capped)",
                "• 7 PNG figures + CSV/JSON/log outputs",
            ],
        ),
        (
            26.2,
            24.4,
            "Controlled Disease Ablations (N=839)",
            [
                "• Exp A (Baseline):   94.16% | 0.939 MF1 | 0.993 AUC",
                "• Exp B (Rich Aug):   93.09% | 100.0% Leaf Spot R",
                "• Exp C (Partial FT): 89.39% | blocks 11–17 only",
                "• Exp D (Sqrt-CW):    94.16% | 0.941 MF1 | 93.5% Anth",
                "• Source: run_disease_experiments.py",
            ],
        ),
        (
            52.3,
            24.0,
            "Selection & Root-Cause Findings",
            [
                ("• Retained Production Model A:", {"weight": "bold", "color": PALETTE["green_edge"]}),
                "  Best Macro R (0.953), AUC (0.993) & Clean (94.15%)",
                "• Anth↔Healthy (31/49 errors): low light + dup label",
                "• Priority #1 bottleneck: resize vs center_crop",
                "  (94.16% memmap vs 75.57% cropped full-res)",
            ],
        ),
        (
            78.0,
            20.5,
            "Automated QA & Legacy Context",
            [
                ("• pytest tests/: 17 / 17 Passed", {"weight": "bold", "color": PALETTE["green_edge"]}),
                "  (10 irrigation + 7 disease & AppTest)",
                "• Live HTTP /_stcore/health → 200 OK",
                "• ESP32 hardware swap ready via interface",
                "• IEEE Hybrid MLP-CNN (94.36%) preserved",
            ],
        ),
    ]

    for idx, (bx, bw, title, lines) in enumerate(g_boxes):
        draw_rounded_box(ax, bx, gy, bw, gh, PALETTE["green_edge"], PALETTE["green_fill"], lw=1.6)
        draw_rounded_box(ax, bx + 0.6, gy + gh - 3.6, bw - 1.2, 3.0, edge=PALETTE["green_edge"], fill=PALETTE["green_head"], lw=0.8, radius=0.45, zorder=3)
        ax.text(bx + bw / 2, gy + gh - 2.1, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["green_edge"], zorder=4)
        draw_lines(ax, bx + 0.9, gy + gh - 4.7, lines, line_step=2.45, fontsize=7.65)
        if idx < len(g_boxes) - 1:
            next_bx = g_boxes[idx + 1][0]
            draw_arrow(ax, bx + bw + 0.15, gy + gh / 2, next_bx - 0.15, gy + gh / 2, PALETTE["green_edge"])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    png_path = REPORTS_DIR / "system_architecture_implemented.png"
    svg_path = REPORTS_DIR / "system_architecture_implemented.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.22, facecolor=PALETTE["bg"])
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.22, facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    build_diagram()
