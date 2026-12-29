"""Model inference shared by the Streamlit app (and usable from any script): ONNX Runtime + Grad-CAM heat-map + recommendation."""
import json, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent
SIZE = 224


def jet(v):
    """Matplotlib-style 'jet' colour map for an array in [0,1] -> uint8 RGB."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1); g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1); b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype("uint8")


class Diagnoser:
    def __init__(self, model_dir=ROOT / "models"):
        model_dir = Path(model_dir)
        self.sess = ort.InferenceSession(str(model_dir / "plant_disease_model.onnx"), providers=["CPUExecutionProvider"])
        self.info = json.loads((model_dir / "class_info.json").read_text())
        self.metrics = json.loads((model_dir / "metrics.json").read_text())
        self.threshold = self.metrics.get("confidence_threshold", 0.6)

    def predict(self, image: Image.Image, top_k=3):
        """image -> dict(label index, confidence, top-k, heat-map overlay, recommendation, latency)."""
        im = image.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)                  # same pre-processing as training (resize to 224x224, scale to 0-1)
        x = np.asarray(im, dtype="float32").transpose(2, 0, 1)[None] / 255.0            # normalisation with ImageNet mean/std happens INSIDE the ONNX graph
        t0 = time.perf_counter(); logits, cam = self.sess.run(None, {"image": x}); ms = (time.perf_counter() - t0) * 1000
        z = logits[0] - logits[0].max(); p = np.exp(z) / np.exp(z).sum(); order = np.argsort(-p); k = int(order[0])
        c = np.maximum(cam[0, k], 0); c = c / (c.max() + 1e-8)                          # Grad-CAM == ReLU(CAM) for a global-average-pool + linear head
        c = np.asarray(Image.fromarray(c.astype("float32"), mode="F").resize((SIZE, SIZE), Image.BILINEAR))
        heat = jet(np.clip(c, 0, 1)); overlay = Image.fromarray((np.asarray(im) * 0.55 + heat * 0.45).astype("uint8"))
        a = self.info[k]; ok = bool(p[k] >= self.threshold)
        if not ok: rec = "Uncertain - the model is not confident. Retake the photo (single leaf, good daylight, plain background, in focus) or ask a local agricultural expert."
        elif a["healthy"]: rec = f"{a['headline']} - no action needed, keep monitoring."
        else: rec = f"{a['headline']} -> Suggested action: {a['actions'][0]}."
        return dict(index=k, info=a, confidence=float(p[k]), confident=ok, top=[(self.info[int(i)]["name"], float(p[i])) for i in order[:top_k]],
                    probs=p, resized=im, overlay=overlay, recommendation=rec, latency_ms=ms)
