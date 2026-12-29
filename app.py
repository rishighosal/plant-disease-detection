"""PlantDoctor AI - Streamlit app.  Run:  streamlit run app.py
Upload a leaf photo -> disease, confidence, Grad-CAM heat-map and a recommended action (EfficientNet-B0 exported to ONNX)."""
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image
from inference import Diagnoser, ROOT

st.set_page_config(page_title="PlantDoctor AI", page_icon="🌿", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1180px}
.hero{background:linear-gradient(120deg,#1b5e20,#2e7d32);color:#fff;border-radius:14px;padding:20px 26px;margin-bottom:14px}
.hero h1{margin:0;font-size:2rem}.hero p{margin:.3rem 0 0;opacity:.92}
.rec{border-left:6px solid #2e7d32;background:#f1f8e9;border-radius:8px;padding:.8rem 1rem;margin:.6rem 0;color:#1d2b1f}
.rec.warn{border-color:#ef8f00;background:#fff4e5}.rec.bad{border-color:#c62828;background:#fdecea}
.sev{display:inline-block;color:#fff;border-radius:99px;padding:2px 12px;font-size:.85rem;font-weight:600}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model…")
def get_model(): return Diagnoser()


D = get_model(); m = D.metrics; t = m["test_metrics"]
st.markdown(f"<div class='hero'><h1>🌿 PlantDoctor AI</h1><p>Detect plant diseases from a leaf photo in real time: pepper, potato and tomato (15 classes). "
            f"Model: EfficientNet-B0 · test accuracy {t['accuracy']:.2%}</p></div>", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["🔍 Diagnose", "📊 Model performance", "ℹ️ About"])

with tab1:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        src = st.radio("Image source", ["Upload a photo", "Use the camera", "Try a sample leaf"], horizontal=True)
        img = None
        if src == "Upload a photo":
            f = st.file_uploader("Leaf image (JPG / PNG)", type=["jpg", "jpeg", "png"])
            img = Image.open(f) if f else None
        elif src == "Use the camera":
            f = st.camera_input("Take a photo of a single leaf"); img = Image.open(f) if f else None
        else:
            samples = sorted((ROOT / "samples").glob("*.jpg"))
            labels = {p: D.info[int(p.stem.split("_")[0])]["name"] for p in samples}
            pick = st.selectbox("Sample", samples, format_func=lambda p: labels[p]) if samples else None
            img = Image.open(pick) if pick else None
            st.caption("Samples are from the public PlantVillage dataset (some may have been seen during training).")
        if img is not None:
            st.image(img, caption="Input")
    with right:
        if img is None:
            st.info("Choose or upload a leaf image to get a diagnosis.")
        else:
            r = D.predict(img); a = r["info"]
            c1, c2 = st.columns(2); c1.image(r["resized"], caption="Original (224×224)"); c2.image(r["overlay"], caption="Grad-CAM: where the model looked")
            if r["confident"]:
                st.subheader(a["name"])
                sev = {"none": ("Healthy", "#2e7d32"), "low": ("Low", "#7cb342"), "low-moderate": ("Low-moderate", "#9e9d24"), "moderate": ("Moderate", "#ef8f00"), "moderate-high": ("Moderate-high", "#e65100"),
                       "high": ("High", "#d84315"), "very high": ("Very high", "#b71c1c")}.get(a["severity"], ("Unknown", "#757575"))
                st.markdown(f"<span class='sev' style='background:{sev[1]}'>Severity: {sev[0]}</span>" if not a["healthy"] else f"<span class='sev' style='background:{sev[1]}'>Healthy</span>", unsafe_allow_html=True)
            else:
                st.subheader("Uncertain result")
            st.progress(min(r["confidence"], 1.0), text=f"Confidence: {r['confidence']:.1%}")
            cls = "" if (a["healthy"] and r["confident"]) else ("warn" if not r["confident"] or a["severity"] not in ("high", "very high") else "bad")
            st.markdown(f"<div class='rec {cls}'><b>{r['recommendation']}</b></div>", unsafe_allow_html=True)
            if r["confident"]:
                st.markdown("**Recommended actions**\n" + "\n".join(f"- {x}" for x in a["actions"]))
                with st.expander("Symptoms, cause and prevention"):
                    if a["cause"]: st.markdown(f"**Cause:** {a['cause']}")
                    st.markdown(f"**What to look for:** {a['symptoms']}\n\n**Prevention:** {a['prevention']}")
            st.markdown("**Other possibilities**")
            st.bar_chart(pd.DataFrame(r["top"], columns=["class", "probability"]).set_index("class"), horizontal=True, height=150)
            st.caption(f"Prediction latency: {r['latency_ms']:.0f} ms (CPU). Advisory only: confirm with a local agricultural extension officer and follow product labels before applying any chemical.")

with tab2:
    st.subheader("Held-out test set")
    k = st.columns(6)
    for col, (v, l) in zip(k, [(f"{t['accuracy']:.2%}", "accuracy"), (f"{t['precision_macro']:.2%}", "precision (macro)"), (f"{t['recall_macro']:.2%}", "recall (macro)"),
                               (f"{t['f1_macro']:.2%}", "F1 (macro)"), (f"{m['images']['test']:,}", "test images"), (f"{m['system']['size (MB, fp32)']:.0f} MB", "model size")]):
        col.metric(l, v)
    st.markdown("**Model comparison (test set)**"); cmp_ = pd.DataFrame(m["all_models"]).T[["accuracy", "precision_macro", "recall_macro", "f1_macro"]].round(4)
    st.dataframe(cmp_)
    figs = ROOT / "outputs" / "figures"
    for title, fn in [("Confusion matrix", "confusion_matrix.png"), ("Training curves - EfficientNet-B0", "history_efficientnet_b0.png"), ("Grad-CAM examples", "gradcam.png")]:
        if (figs / fn).exists(): st.markdown(f"**{title}**"); st.image(str(figs / fn))
    rep = ROOT / "outputs" / "tables" / "classification_report.csv"
    if rep.exists():
        with st.expander("Per-class precision / recall / F1"): st.dataframe(pd.read_csv(rep, index_col=0).round(3))

with tab3:
    st.markdown(f"""
**How it works**
1. The photo is resized to 224×224 and normalised exactly as during training.
2. An **EfficientNet-B0** network (transfer learning from ImageNet, fine-tuned on PlantVillage with rotation, flip, zoom and brightness augmentation) predicts one of **{len(D.info)} classes**. It is exported to ONNX and run with ONNX Runtime, so the app is light and fast.
3. **Grad-CAM** highlights the regions that drove the prediction.
4. The prediction is matched to an agronomy knowledge base to give a plain-language recommended action.

**Data:** {m['images']['train']:,} training / {m['images']['val']:,} validation / {m['images']['test']:,} test images (stratified split), PlantVillage.

**Limitations:** PlantVillage photos were taken in a lab on a plain background. Accuracy on field photos with clutter, shadows or several leaves can be lower. Below {D.threshold:.0%} confidence the app asks for a better photo.
Recommendations are generic guidance, not a prescription.
""")
