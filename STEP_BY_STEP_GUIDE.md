# Step-by-step: from these files to a finished submission

You already did the hard part (training: 99.61 % test accuracy). Everything else is in this folder. Plan about **45 minutes**.

## Step 1 - Look at what you have (5 min)
| Item | What it is |
|---|---|
| `notebook/plantvillage-labmentix.ipynb` + `src/train_plant_disease.py` | the deep-learning code (data prep, baseline CNN, transfer learning, evaluation, Grad-CAM, export) |
| `models/` | trained models (`.pt`, `.onnx`) + class names, advice and metrics |
| `app.py`, `inference.py` | Streamlit web app |
| `docs/` | the **github.io** website (index.html, model, ONNX Runtime Web) |
| `report/Project_Report.pdf` | project report (dataset, method, results, limitations) |
| `outputs/figures` | confusion matrix, Grad-CAM, training curves... |

## Step 2 - Test the Streamlit app on your computer (5 min, optional but recommended)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Pick *Try a sample leaf* or upload a leaf photo. You should see the disease, confidence, heat-map and recommended actions.

## Step 3 - Put it on GitHub (10 min)
1. github.com → **New repository** → name e.g. `plant-disease-detection` → **Public** (GitHub Pages is free only for public repos) → Create.
2. **Easiest (web upload):** *Add file → Upload files* → drag in everything from the unzipped folder **including the `docs` folder** (drag the folders themselves) → *Commit changes*.
   GitHub's web page accepts at most 100 files per upload and 25 MB per file (largest file here: 15 MB), so upload in two batches if needed: first `docs/`, then the rest.
3. **Or with git:**
```bash
git init && git add . && git commit -m "Plant disease detection"
git branch -M main && git remote add origin https://github.com/<you>/<repo>.git && git push -u origin main
```

## Step 4 - Turn on the github.io page (3 min)
1. Repository → **Settings → Pages**.
2. *Source:* **Deploy from a branch** → Branch **main** → Folder **/docs** → **Save**. (Only `/ (root)` and `/docs` can be chosen - that is why the site lives in `docs/`.)
3. Wait 1-2 minutes, refresh. The link appears at the top: `https://<you>.github.io/<repo>/`.
4. Open it: the model (16 MB) loads once, then click a sample leaf or upload a photo. On a phone, **Take photo** opens the camera.

## Step 5 - (Optional) Deploy the Streamlit app to the cloud (5 min)
1. share.streamlit.io → sign in with GitHub → **New app**.
2. Repository: yours · Branch: `main` · Main file path: **`app.py`** → **Deploy**.
3. After a few minutes you get `https://<name>.streamlit.app`. (If the build fails, send me the log - the usual cause is a Python-version package mismatch.)

## Step 6 - Fill in the links (2 min)
Edit `README.md` on GitHub (pencil icon) and replace `<your-username>`, `<repository>`, `<your-app>` with your real links.

## Step 7 - What to submit (matches the brief's deliverables)
| Brief deliverable | Submit |
|---|---|
| 1. Source code | GitHub repo link (notebook + `src/` + `app.py`) - or the notebook file |
| 2. Trained model | `models/plant_disease_model.pt` (and `.onnx`) - in the repo |
| 3. Web application | the **github.io link** (and Streamlit link if deployed) |
| 4. Project report | `report/Project_Report.pdf` |
| 5. Visualisations | `outputs/figures/` (confusion matrix, Grad-CAM) - also in the report |

## Step 8 - Demo script (2 minutes)
1. Open the github.io page → *"It runs entirely in the browser, photos never leave the device."*
2. Click a **Potato late blight** sample → disease, **confidence**, **Grad-CAM** (toggle Original / heat-map), recommended action, severity.
3. Upload a **non-leaf image** → *"Uncertain - retake the photo"*: the system does not guess.
4. Show the metrics panel: **99.61 % accuracy**, 3,094 test images, 16 MB model, prediction in ~0.1 s.
5. Mention honestly: trained on lab photos; field photos may be lower; advice is generic guidance.

## Troubleshooting
- **github.io shows 404:** Pages needs a few minutes; check *Settings → Pages* says "Your site is live", folder is `/docs`, and `docs/index.html` exists in the repo.
- **"Could not load the model" on the page:** the files `docs/model.onnx` and the whole `docs/ort/` folder must be uploaded (the `.wasm` file is 15 MB). Hard-refresh with Ctrl+Shift+R.
- **Streamlit says model file not found:** `models/plant_disease_model.onnx` must be in the repo next to `app.py`.
- **Predictions look unsure on your own photos:** use one leaf, daylight, plain background; the model was trained on such images.
