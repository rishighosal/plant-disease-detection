# 🌿 PlantDoctor AI - Automated Plant Disease Detection (Deep Learning + Cloud Deployment)

Upload a leaf photo → get the disease, a confidence score, a **Grad-CAM heat-map** and an **actionable recommendation** in real time.
Pepper · Potato · Tomato - **15 classes**, **99.61 % test accuracy** (EfficientNet-B0, transfer learning).

| | |
|---|---|
| 🌐 **Live web app (GitHub Pages, runs in your browser)** | `https://rishighosal.github.io/plant-disease-detection/` |
| 🖥️ **Streamlit app** | `https://plant-disease-detection-rishighosal.streamlit.app/` (or run locally, see below) |
| 📄 **Project report** | [`report/Project_Report.pdf`](report/Project_Report.pdf) |

## Results (held-out test set, 3,094 images)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Baseline CNN (from scratch) | 97.25 % | 94.67 % | 97.50 % | 95.80 % |
| MobileNetV2 (transfer learning) | 98.80 % | 98.56 % | 99.02 % | 98.77 % |
| **EfficientNet-B0 (transfer learning)** | **99.61 %** | **99.14 %** | **99.76 %** | **99.44 %** |

Model size 16 MB (ONNX) · CPU latency ≈ 13-30 ms per image · runs in the browser (≈ 60-140 ms).

## Repository structure
```
notebook/plantvillage-labmentix.ipynb   executed training notebook (Kaggle, 2 x T4): data prep, baseline, transfer learning, evaluation, Grad-CAM, export
src/train_plant_disease.py              the same pipeline as a Python script
models/                                 trained models, stored separately from the code: .pt (PyTorch), .onnx, class_info.json, metrics.json
app.py, inference.py                    Streamlit app + ONNX inference / Grad-CAM / recommendation logic
docs/                                   GitHub Pages site (index.html + ONNX Runtime Web + model) - serves from /docs
outputs/figures, outputs/tables         confusion matrix, Grad-CAM, training curves, reports (csv)
report/Project_Report.pdf               project report
samples/                                sample leaf images for the demo
```

## Run the Streamlit app locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
## Re-train
Open `notebook/plantvillage-labmentix.ipynb` on Kaggle or Colab with a **T4 GPU**, attach/download PlantVillage, set `DATA_DIR`, *Run All* (≈ 1.5 h). Copy the produced `plant_disease_artifacts` files into `models/`.

## How it works
1. Images are resized to 224×224, normalised, and augmented (rotation, flips, zoom, brightness).
2. EfficientNet-B0 (ImageNet pre-trained) is trained in two stages: new classifier only, then fine-tuning the top of the backbone (AdamW, one-cycle LR, label smoothing, class-weighted loss, mixed precision).
3. The model is exported to ONNX with the class-activation maps as a second output (for this head Grad-CAM = ReLU(CAM)), so any client can draw the heat-map without back-propagation.
4. A knowledge base turns the predicted class into a recommended action; low-confidence predictions (< 60 %) ask the user to retake the photo.

## Limitations
Trained on laboratory PlantVillage photos (plain background); field photos may be less accurate. The random split can contain several views of the same leaf, so 99.6 % is an upper bound for unseen leaves. Advice is generic guidance: confirm with a local agricultural extension officer and follow product labels before applying any chemical.
