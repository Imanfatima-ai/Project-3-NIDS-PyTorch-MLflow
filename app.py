import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="NIDS Project 3 | AutoMind", page_icon="🛡️", layout="wide")

# --- AutoMind Color Palette ---
BG_DARK = "#040B16"
SURFACE_DARK = "#0A1428"
TABLE_BG = "#08162E"
TABLE_HEADER_BG = "#0B294A"
SURFACE_ALT = "#0F1E3A"
BORDER_COLOR = "#1B2A4A"
THIN_BORDER = "rgba(0, 212, 255, 0.35)"
CYAN = "#00D4FF"
BLUE = "#2B8CFF"
PURPLE = "#8A4FFF"
TEXT_WHITE = "#FFFFFF"
TEXT_MUTED = "#A5B8D4"

# Inject Custom CSS for AutoMind Theme (narrow borders + cyan blue headings)
st.markdown(f"""
<style>
    /* Main app & sidebar background */
    .stApp {{
        background-color: {BG_DARK};
        color: {TEXT_WHITE};
    }}
    [data-testid="stSidebar"] {{
        background-color: {SURFACE_DARK};
        border-right: 1px solid {BORDER_COLOR};
    }}

    /* Gradient Main Title */
    h1 {{
        background: linear-gradient(90deg, {CYAN} 0%, {BLUE} 50%, {PURPLE} 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }}

    /* Subheaders */
    h2, h3 {{
        color: {TEXT_WHITE};
        border-bottom: 1px solid rgba(0, 212, 255, 0.25);
        padding-bottom: 6px;
    }}

    /* Metric Cards */
    [data-testid="stMetric"] {{
        background-color: {SURFACE_DARK};
        border: 1px solid {BORDER_COLOR};
        border-top: 2px solid {CYAN};
        border-radius: 10px;
        padding: 16px 20px;
    }}
    [data-testid="stMetricLabel"] {{
        color: {TEXT_MUTED} !important;
        font-weight: 600;
    }}
    [data-testid="stMetricValue"] {{
        color: {TEXT_WHITE} !important;
    }}

    /* Sidebar Radio & Navigation */
    [data-testid="stSidebar"] .stRadio label {{
        color: {TEXT_WHITE};
        padding: 4px 0;
    }}

    /* Link Buttons & Primary Buttons */
    .stLinkButton a, .stButton button {{
        background: linear-gradient(90deg, {CYAN} 0%, {PURPLE} 100%) !important;
        color: {TEXT_WHITE} !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: opacity 0.2s ease-in-out;
    }}
    .stLinkButton a:hover, .stButton button:hover {{
        opacity: 0.88;
    }}

    /* Narrow border for st.dataframe (avoid double borders / glow) */
    [data-testid="stDataFrame"] {{
        border: 1px solid {THIN_BORDER} !important;
        border-radius: 8px !important;
        box-shadow: none !important;
        overflow: hidden;
    }}
    [data-testid="stDataFrame"] > div {{
        border: none !important;
        box-shadow: none !important;
    }}

    /* Styled AutoMind HTML Tables (cyan headings + narrow 1px borders) */
    .automind-table-wrap {{
        width: 100%;
        max-height: 460px;
        overflow: auto;
        border: 1px solid {THIN_BORDER};
        border-radius: 8px;
        background-color: {TABLE_BG};
        margin: 8px 0 14px 0;
    }}
    table.automind-table {{
        width: 100%;
        border-collapse: collapse;
        background-color: {TABLE_BG};
        color: {TEXT_WHITE};
        font-size: 0.92rem;
    }}
    table.automind-table thead th {{
        position: sticky;
        top: 0;
        z-index: 1;
        background-color: {TABLE_HEADER_BG};
        color: {CYAN} !important;
        font-weight: 700;
        text-align: left;
        padding: 10px 14px;
        border-bottom: 1px solid {CYAN};
        border-right: 1px solid rgba(0, 212, 255, 0.20);
        white-space: nowrap;
    }}
    table.automind-table thead th:last-child {{
        border-right: none;
    }}
    table.automind-table tbody td {{
        padding: 9px 14px;
        background-color: {TABLE_BG};
        color: {TEXT_WHITE};
        border-bottom: 1px solid rgba(43, 140, 255, 0.16);
        border-right: 1px solid rgba(43, 140, 255, 0.12);
    }}
    table.automind-table tbody td:last-child {{
        border-right: none;
    }}
    table.automind-table tbody tr:last-child td {{
        border-bottom: none;
    }}
    table.automind-table tbody tr:hover td {{
        background-color: #11284D;
    }}

    /* Info / Alert Boxes */
    [data-testid="stAlert"] {{
        background-color: {SURFACE_DARK};
        border-left: 3px solid {PURPLE};
        color: {TEXT_WHITE};
    }}

    /* Code Blocks */
    pre, code {{
        background-color: {SURFACE_DARK} !important;
        border: 1px solid {BORDER_COLOR} !important;
        color: {CYAN} !important;
    }}

    /* Dividers & Captions */
    hr {{
        border-color: {BORDER_COLOR} !important;
    }}
    .stCaption {{
        color: {TEXT_MUTED} !important;
    }}
</style>
""", unsafe_allow_html=True)


def render_table(df: pd.DataFrame, float_fmt: str = ".4f"):
    """Render a dark-blue AutoMind table with cyan blue headers and narrow 1px borders."""
    clean = df.copy()
    if "Unnamed: 0" in clean.columns:
        clean = clean.rename(columns={"Unnamed: 0": "Class / Metric"})

    headers_html = "".join(f"<th>{col}</th>" for col in clean.columns)
    rows_html = []
    for _, row in clean.iterrows():
        cells = []
        for col in clean.columns:
            val = row[col]
            if pd.isna(val):
                text = ""
            elif isinstance(val, (float, np.floating)):
                text = format(float(val), float_fmt)
            else:
                text = str(val)
            align = "right" if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool) else "left"
            cells.append(f'<td style="text-align:{align};">{text}</td>')
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    html = (
        '<div class="automind-table-wrap">'
        '<table class="automind-table">'
        f"<thead><tr>{headers_html}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def style_plotly(fig, title=None, colorbar_title=None):
    """Apply AutoMind dark navy + cyan/purple styling to Plotly figures, axis text, and legends."""
    x_title = fig.layout.xaxis.title.text if fig.layout.xaxis and fig.layout.xaxis.title else None
    y_title = fig.layout.yaxis.title.text if fig.layout.yaxis and fig.layout.yaxis.title else None

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SURFACE_DARK,
        font=dict(color=TEXT_WHITE, family="sans-serif"),
        title=dict(
            text=title,
            font=dict(color=CYAN, size=18, family="sans-serif"),
            x=0.0,
        ) if title else None,
        legend=dict(
            bgcolor=SURFACE_ALT,
            bordercolor=BLUE,
            borderwidth=1,
            font=dict(color=TEXT_WHITE, size=12),
            title=dict(font=dict(color=CYAN, size=12)),
        ),
        xaxis=dict(
            gridcolor=BORDER_COLOR,
            zerolinecolor=BORDER_COLOR,
            linecolor=CYAN,
            linewidth=1.2,
            color=CYAN,
            title=dict(text=x_title, font=dict(color=CYAN, size=13, weight="bold")),
            tickfont=dict(color=BLUE, size=11),
        ),
        yaxis=dict(
            gridcolor=BORDER_COLOR,
            zerolinecolor=BORDER_COLOR,
            linecolor=PURPLE,
            linewidth=1.2,
            color=PURPLE,
            title=dict(text=y_title, font=dict(color=PURPLE, size=13, weight="bold")),
            tickfont=dict(color=CYAN, size=11),
        ),
        hoverlabel=dict(
            bgcolor=SURFACE_ALT,
            bordercolor=CYAN,
            font=dict(color=TEXT_WHITE, size=12),
        ),
        margin=dict(l=55, r=30, t=55 if title else 30, b=55),
    )
    fig.update_traces(
        textfont=dict(color=TEXT_WHITE, size=11),
        selector=dict(type="bar"),
    )
    if fig.data and hasattr(fig.data[0], "colorbar") and fig.data[0].colorbar is not None:
        fig.update_coloraxes(
            colorbar=dict(
                title=dict(text=colorbar_title or "", font=dict(color=CYAN, size=12)),
                tickfont=dict(color=TEXT_WHITE, size=11),
                outlinecolor=BLUE,
                outlinewidth=1,
                bgcolor=SURFACE_DARK,
            )
        )
    return fig


BASE = Path(__file__).resolve().parent
ASSETS = BASE / "app" / "assets"

st.write("Assets folder:", ASSETS)
st.write("Assets folder exists:", ASSETS.exists())
st.write("Files found:", [f.name for f in ASSETS.glob("*")])


class FinalTunedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(88, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3368209952651108),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3368209952651108),
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 15)
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def get_model():
    model = FinalTunedMLP()
    state = torch.load(ASSETS / "final_model_state_dict.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@st.cache_data
def get_json(name):
    p = ASSETS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def get_csv(name):
    p = ASSETS / name
    return pd.read_csv(p) if p.exists() else None


metrics = get_json("metrics.json") or {
    "test_accuracy": .9511347372725414, "test_macro_precision": .8229001368594779,
    "test_macro_recall": .8379228421736785, "test_macro_f1": .8101216035331329,
    "test_weighted_f1": .949886046491595, "best_validation_macro_f1": .8507161011170299,
    "best_epoch": 16, "test_samples": 9782
}
classes = get_json("class_names.json") or [
    "Benign", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest",
    "DoS slowloris", "FTP-Patator", "Heartbleed", "Infiltration", "PortScan",
    "SSH-Patator", "Web Attack Brute Force", "Web Attack Sql Injection", "Web Attack XSS"
]

st.sidebar.title("🛡️ NIDS Project 3")
st.sidebar.caption("PyTorch • Optuna • MLflow")
page = st.sidebar.radio(
    "Dashboard",
    [
        "Project Overview",
        "Model Performance",
        "Attack Classification",
        "Training & Optuna",
        "Prediction Demo",
        "MLflow Tracking",
    ],
)

st.title("Network Intrusion Detection System")
st.caption("Project 3 — Deep Learning classification of network traffic")

if page == "Project Overview":
    st.header("Project Overview")
    st.write("This project uses a PyTorch multilayer perceptron to classify CIC-IDS2017 network-flow records into benign traffic and 14 attack categories.")
    a, b, c, d = st.columns(4)
    a.metric("Test accuracy", f'{metrics["test_accuracy"]*100:.2f}%')
    b.metric("Macro F1", f'{metrics["test_macro_f1"]*100:.2f}%')
    c.metric("Weighted F1", f'{metrics["test_weighted_f1"]*100:.2f}%')
    d.metric("Test records", f'{metrics.get("test_samples", 9782):,}')
    st.subheader("Project workflow")
    st.markdown("1. Clean and prepare CIC-IDS2017 data.\n2. Train a PyTorch MLP.\n3. Optimize hyperparameters with Optuna.\n4. Track experiments using MLflow on Databricks.\n5. Evaluate the final model on the held-out test partition.")
    st.subheader("Final architecture")
    st.code("Input (88) → Linear(512) → BatchNorm → ReLU → Dropout\n→ Linear(256) → BatchNorm → ReLU → Dropout\n→ Linear(64) → ReLU → Linear(15)")
    st.info("This is an offline demonstration using prepared test records, not a live network traffic monitor.")

elif page == "Model Performance":
    st.header("Final Model Performance")
    cols = st.columns(5)
    for col, (label, key) in zip(
        cols,
        [
            ("Accuracy", "test_accuracy"),
            ("Macro Precision", "test_macro_precision"),
            ("Macro Recall", "test_macro_recall"),
            ("Macro F1", "test_macro_f1"),
            ("Weighted F1", "test_weighted_f1"),
        ],
    ):
        col.metric(label, f'{metrics[key]*100:.2f}%')
    comparison = pd.DataFrame({
        "Metric": ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"],
        "Baseline": [.9508, .8622, .8156, .7966, .9479],
        "Optuna-tuned": [
            metrics["test_accuracy"],
            metrics["test_macro_precision"],
            metrics["test_macro_recall"],
            metrics["test_macro_f1"],
            metrics["test_weighted_f1"],
        ],
    })
    chart = comparison.melt("Metric", var_name="Model", value_name="Score")
    fig = px.bar(
        chart,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".3f",
        range_y=[0, 1.05],
        color_discrete_map={"Baseline": PURPLE, "Optuna-tuned": CYAN},
        labels={"Metric": "Evaluation Metric", "Score": "Score", "Model": "Model Variant"},
    )
    st.plotly_chart(style_plotly(fig, "Baseline vs. Optuna-Tuned Model"), use_container_width=True)
    render_table(comparison)
    st.caption("Both models were evaluated on the same held-out test partition; this is not an independent second test.")

elif page == "Attack Classification":
    st.header("Attack Classification Analysis")
    cm = get_csv("confusion_matrix.csv")
    report = get_csv("classification_report.csv")
    if cm is not None:
        cm = cm.set_index(cm.columns[0])
        fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            color_continuous_scale=[[0.0, SURFACE_DARK], [0.35, BLUE], [0.7, CYAN], [1.0, PURPLE]],
            labels={"x": "Predicted Class", "y": "Actual Class", "color": "Records"},
        )
        st.plotly_chart(style_plotly(fig, "Confusion Matrix", colorbar_title="Records"), use_container_width=True)
    else:
        st.warning("confusion_matrix.csv is missing from assets.")
    if report is not None:
        st.subheader("Classification report")
        render_table(report)
    else:
        st.warning("classification_report.csv is missing from assets.")

elif page == "Training & Optuna":
    st.header("Training History and Optuna Optimization")
    history = get_csv("training_history.csv")
    trials = get_csv("optuna_trials.csv")
    if history is not None:
        loss = history.melt("epoch", value_vars=["train_loss", "validation_loss"], var_name="Loss", value_name="Value")
        fig_loss = px.line(
            loss,
            x="epoch",
            y="Value",
            color="Loss",
            markers=True,
            color_discrete_map={"train_loss": CYAN, "validation_loss": PURPLE},
            labels={"epoch": "Epoch", "Value": "Loss", "Loss": "Loss Curve"},
        )
        st.plotly_chart(style_plotly(fig_loss, "Training and Validation Loss"), use_container_width=True)

        fig_f1 = px.line(
            history,
            x="epoch",
            y="validation_macro_f1",
            markers=True,
            color_discrete_sequence=[BLUE],
            labels={"epoch": "Epoch", "validation_macro_f1": "Validation Macro F1"},
        )
        st.plotly_chart(style_plotly(fig_f1, "Validation Macro F1"), use_container_width=True)
        st.caption("Epoch history values are rounded recorded values; best checkpoint was selected at epoch 16.")
    else:
        st.warning("training_history.csv is missing.")
    if trials is not None:
        fig_trials = px.bar(
            trials,
            x="trial",
            y="validation_macro_f1",
            text_auto=".4f",
            color="validation_macro_f1",
            color_continuous_scale=[PURPLE, BLUE, CYAN],
            labels={"trial": "Optuna Trial", "validation_macro_f1": "Validation Macro F1"},
        )
        st.plotly_chart(style_plotly(fig_trials, "Optuna Trial Scores", colorbar_title="Macro F1"), use_container_width=True)
        render_table(trials)
        st.markdown("**Best trial: 3** — hidden layers 512 and 256; dropout 0.3368; learning rate 0.0014448; weight decay 0.0000251.")
    else:
        st.warning("optuna_trials.csv is missing.")

elif page == "Prediction Demo":
    st.header("Interactive Prediction Demonstration")
    samples = get_csv("test_samples.csv")
    if samples is None:
        st.error("test_samples.csv is missing from assets.")
    else:
        feature_cols = [f"f{i}" for i in range(88)]
        if not all(x in samples.columns for x in feature_cols):
            st.error("Expected 88 feature columns were not found.")
        else:
            n = st.number_input("Test record number", 1, len(samples), 1, 1)
            row = samples.iloc[int(n) - 1]
            try:
                model = get_model()
                x = torch.tensor(row[feature_cols].to_numpy(dtype=np.float32)).unsqueeze(0)
                with torch.no_grad():
                    probs = torch.softmax(model(x), dim=1).numpy()[0]
                pred_idx = int(np.argmax(probs))
                predicted = classes[pred_idx]
                actual = str(row["true_label"])
                left, right = st.columns(2)
                left.metric("Predicted class", predicted)
                right.metric("Actual class", actual)
                st.metric("Prediction confidence", f"{probs[pred_idx]*100:.2f}%")
                if predicted == actual:
                    st.success("Prediction matches the actual test label.")
                else:
                    st.warning("Prediction differs from the actual test label.")
                prob_df = pd.DataFrame({"Class": classes, "Probability": probs}).sort_values("Probability")
                fig_prob = px.bar(
                    prob_df,
                    x="Probability",
                    y="Class",
                    orientation="h",
                    color="Probability",
                    color_continuous_scale=[PURPLE, BLUE, CYAN],
                    labels={"Probability": "Predicted Probability", "Class": "Traffic Class"},
                )
                st.plotly_chart(style_plotly(fig_prob, "Class Probabilities", colorbar_title="Probability"), use_container_width=True)
            except Exception as e:
                st.error(f"Model loading or prediction failed: {e}")

elif page == "MLflow Tracking":
    st.header("MLflow Experiment Tracking")
    st.markdown("**Experiment:** `Network_Intrusion_PyTorch`\n\n**Final run:** `NIDS_Final_Tuned_PyTorch_Model`\n\n**Run status:** FINISHED\n\n**Tracking:** Databricks MLflow\n\n**Logged model ID:** `m-cab2d41d60844984a733175ec4290067`")
    st.link_button(
        "Open final model in Databricks MLflow",
        "https://dbc-f9c9159d-b937.cloud.databricks.com/ml/experiments/471162922155942/models/m-cab2d41d60844984a733175ec4290067?o=7474655222711428",
    )
    st.caption("Databricks sign-in may be required.")

st.sidebar.divider()
st.sidebar.caption("Project 3 • PyTorch + Optuna + MLflow")
