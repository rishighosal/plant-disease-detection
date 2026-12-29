"""Automated Plant Disease Detection - training pipeline (exported from the Kaggle notebook, same code).
Data preparation -> baseline CNN -> transfer learning (MobileNetV2, EfficientNet-B0) -> evaluation -> Grad-CAM -> ONNX export.
Run on a GPU machine:  python train_plant_disease.py     (set DATA_DIR in the configuration section first)
Outputs (model, ONNX, metrics, figures) are written to a 'plant_disease_artifacts' folder next to the working directory.
"""
from IPython.display import display            # the notebook uses display(); harmless in a script
import matplotlib; matplotlib.use("Agg")        # no screen needed: plt.show() becomes a no-op, figures are saved to disk

# ====================================================================================================
# notebook cell 0
# ====================================================================================================
import os, sys, re, json, time, random, math, hashlib, shutil, subprocess, warnings, urllib.request, urllib.parse
from pathlib import Path
warnings.filterwarnings("ignore")

def _ensure(pkg):
    try: __import__(pkg)
    except ImportError:
        try: subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", pkg])
        except subprocess.CalledProcessError: subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "--break-system-packages", pkg])
for _p in ("timm", "onnx", "onnxruntime"): _ensure(_p)

import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix)
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm
sns.set_theme(style="whitegrid", context="notebook")

ON_KAGGLE = Path("/kaggle/working").exists()
ON_COLAB = "google.colab" in sys.modules
WORK = Path("/kaggle/working") if ON_KAGGLE else Path("/content") if ON_COLAB else Path("./work")
WORK.mkdir(exist_ok=True, parents=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_GPU = torch.cuda.device_count()
print("Environment:", "Kaggle" if ON_KAGGLE else "Colab" if ON_COLAB else "local", "| device:", DEVICE, "|", f"{N_GPU} x {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else "NO GPU - enable a T4 GPU in the runtime settings!")
def has_internet(url="https://huggingface.co", t=6):
    try: urllib.request.urlopen(url, timeout=t); return True
    except Exception: return False
HAS_NET = has_internet()
if not HAS_NET: print("WARNING: no internet. Pre-trained weights are downloaded from Hugging Face -> Kaggle: Settings > Internet > ON (needs a verified phone number).")
print("torch", torch.__version__, "| timm", timm.__version__)

# ====================================================================================================
# notebook cell 1
# ====================================================================================================
SMOKE_TEST = bool(int(os.environ.get("PD_SMOKE", "0")))       # True = tiny CPU test run (only to check that the notebook works)

# Where the images are. Kaggle: the path of the attached dataset (the notebook searches inside it for the class folders). None = auto-detect / download.
DATA_DIR = "/kaggle/input/datasets/emmarex/plantdisease"
if not (DATA_DIR and Path(DATA_DIR).exists()): DATA_DIR = None

SEED = 42
IMG_SIZE = 224                       # fixed input size
PER_CLASS = None if DATA_DIR else 1000   # max images per class (None = use ALL images; classes with fewer images keep all of them)
USE_MULTI_GPU = True                 # Kaggle "GPU T4 x2": train on both GPUs with nn.DataParallel (set False if you ever see a DataParallel error)
BATCH_SIZE = 64 * (torch.cuda.device_count() if (USE_MULTI_GPU and torch.cuda.is_available()) else 1)
EPOCHS_BASELINE = 12                 # baseline CNN trained from scratch
EPOCHS_HEAD, EPOCHS_FT = 3, 10       # transfer learning: (1) train only the new classifier, (2) fine-tune the top of the backbone
LR_BASELINE, LR_HEAD, LR_FT = 2e-3, 2e-3, 3e-4
UNFREEZE_LAST = 4                    # fine-tuning: unfreeze the last N stages before the classifier ('all' = whole network)
BACKBONES = ["mobilenetv2_100", "efficientnet_b0"]   # trained and compared; add "resnet50" for a third model (slower)
CONF_THRESHOLD = 0.60                # below this confidence the app says "uncertain - retake the photo"
FORCE_RETRAIN = False                # False: reuse checkpoints found in RUN_DIR (lets you resume after a disconnect)

if SMOKE_TEST:
    PER_CLASS, BATCH_SIZE, EPOCHS_BASELINE, EPOCHS_HEAD, EPOCHS_FT, BACKBONES = 8, 16, 1, 1, 1, BACKBONES[:1]

RUN_DIR = WORK / ("run_smoke" if SMOKE_TEST else "run"); RUN_DIR.mkdir(exist_ok=True, parents=True)
FIG_DIR = RUN_DIR / "figures"; FIG_DIR.mkdir(exist_ok=True)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
USE_AMP = DEVICE == "cuda"           # mixed precision: ~2x faster on a T4
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if DEVICE == "cuda": torch.backends.cudnn.benchmark = True
print(f"PER_CLASS={PER_CLASS} | batch {BATCH_SIZE} | epochs baseline {EPOCHS_BASELINE}, head {EPOCHS_HEAD}, fine-tune {EPOCHS_FT} | backbones {BACKBONES}")

# ====================================================================================================
# notebook cell 2
# ====================================================================================================
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
GITHUB_MIRROR = "https://github.com/spMohanty/PlantVillage-Dataset.git"

def n_class_dirs(p):
    return sum(1 for d in Path(p).iterdir() if d.is_dir() and any(f.suffix.lower() in IMG_EXT for f in d.iterdir()))

def find_dataset_root(base, max_depth=4):
    """Folder whose sub-folders are the classes. Prefers colour images (PlantVillage also ships grayscale / segmented copies)."""
    base = Path(base)
    cands = [base] + [d for d in base.rglob("*") if d.is_dir() and len(d.relative_to(base).parts) <= max_depth]
    scored = [(n_class_dirs(p), p) for p in cands]; scored = [s for s in scored if s[0] >= 2]
    if not scored: raise FileNotFoundError(f"no class folders under {base}")
    key = lambda s: (not any(w in str(s[1]).lower() for w in ("segmented", "grayscale")), s[0], "color" in str(s[1]).lower())
    return max(scored, key=key)[1]

def download_plantvillage(dest, per_class=PER_CLASS, workers=16, seed=SEED):
    """Class-balanced download of the colour PlantVillage images (file list via a metadata-only git clone, images via raw.githubusercontent.com)."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True); lst = dest.parent / ".pv_listing"
    if not lst.exists(): subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "-q", GITHUB_MIRROR, str(lst)], check=True)
    files = subprocess.run(["git", "-C", str(lst), "ls-tree", "-r", "--name-only", "HEAD", "raw/color"], capture_output=True, text=True, check=True).stdout.split("\n")
    by = {}
    for f in files:
        if f.lower().endswith(IMG_EXT): by.setdefault(f.split("/")[2], []).append(f)
    rng = random.Random(seed); pick = []
    for c in sorted(by): fs = sorted(by[c]); rng.shuffle(fs); pick += fs if per_class is None else fs[:per_class]
    base = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/"
    def get(f):
        out = dest / f.split("raw/color/")[1]
        if out.exists() and out.stat().st_size > 1000: return 1
        out.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(4):
            try: out.write_bytes(urllib.request.urlopen(urllib.request.Request(base + urllib.parse.quote(f), headers={"User-Agent": "pd"}), timeout=30).read()); return 1
            except Exception: time.sleep(1.5)
        return 0
    t0 = time.time(); ok = 0
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(get, pick), 1):
            ok += r
            if i % 2000 == 0: print(f"  {i:,}/{len(pick):,} images ({time.time() - t0:.0f}s)")
    print(f"downloaded {ok:,}/{len(pick):,} images in {time.time() - t0:.0f}s")
    return dest

def locate_data():
    if os.environ.get("PD_DATA_DIR"): return find_dataset_root(os.environ["PD_DATA_DIR"])          # explicit override
    if DATA_DIR: return find_dataset_root(DATA_DIR)                                                # path set in the config cell
    for base in (["/kaggle/input"] if ON_KAGGLE else []) + [str(WORK / "plantvillage_upload")]:
        if Path(base).exists():
            try: return find_dataset_root(base)
            except FileNotFoundError: pass
    return find_dataset_root(download_plantvillage(WORK / "plantvillage"))

DATA_ROOT = locate_data()
print("Dataset root:", DATA_ROOT, "|", n_class_dirs(DATA_ROOT), "classes")

# ====================================================================================================
# notebook cell 3
# ====================================================================================================
def audit_images(root, cap=PER_CLASS):
    """One row per image. `cap` = max images per class (a reproducible random sample) so every data source - download, Kaggle input, upload - is treated alike."""
    rows = []
    for cls_dir in sorted(d for d in Path(root).iterdir() if d.is_dir()):
        files = sorted(f for f in cls_dir.iterdir() if f.suffix.lower() in IMG_EXT)
        if cap and len(files) > cap: files = sorted(random.Random(SEED).sample(files, cap))
        for f in files:
            r = dict(path=str(f), label=cls_dir.name, bytes=f.stat().st_size, md5=hashlib.md5(f.read_bytes()).hexdigest(), width=None, height=None, mode=None, corrupt=False)
            try:
                with Image.open(f) as im: r.update(width=im.width, height=im.height, mode=im.mode); im.verify()
                with Image.open(f) as im: im.load()                      # full decode catches truncated files
            except Exception: r["corrupt"] = True
            rows.append(r)
    return pd.DataFrame(rows)

t0 = time.time(); audit = audit_images(DATA_ROOT)
print(f"Audited {len(audit):,} images in {time.time() - t0:.0f}s")
display(pd.DataFrame({"images": len(audit), "classes": audit["label"].nunique(), "corrupt files": int(audit["corrupt"].sum()), "duplicate files (same MD5)": int(audit["md5"].duplicated().sum()),
                      "non-RGB images": int((audit["mode"] != "RGB").sum()), "distinct sizes": audit.groupby(["width", "height"]).ngroups}, index=["value"]).T)
display(audit.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).rename("images").to_frame())

# ====================================================================================================
# notebook cell 4
# ====================================================================================================
def clean_images(a, min_side=64):
    """Remove corrupt files, tiny images and exact duplicates. Returns (clean_df, report)."""
    rep, d = [("Images found", len(a), 0)], a.copy()
    for name, keep in [("Corrupt / unreadable files", ~d["corrupt"]), (f"Images smaller than {min_side}px", (d["width"].fillna(0) >= min_side) & (d["height"].fillna(0) >= min_side))]:
        n0 = len(d); d = d[keep.loc[d.index]]; rep.append((name, len(d), n0 - len(d)))
    n0 = len(d); d = d.drop_duplicates(subset="md5"); rep.append(("Exact duplicate images (same MD5)", len(d), n0 - len(d)))
    return d.reset_index(drop=True), pd.DataFrame(rep, columns=["step", "images remaining", "removed"])

clean, report = clean_images(audit); display(report)
# non-RGB files (grayscale / RGBA / palette) are converted to 3-channel RGB when loaded (see LeafDataset)
classes = sorted(clean["label"].unique()); NUM_CLASSES = len(classes); cmap = {c: i for i, c in enumerate(classes)}; clean["y"] = clean["label"].map(cmap)
counts = clean["label"].value_counts().sort_values()
print(f"{NUM_CLASSES} classes | images per class: min {counts.min()}, median {int(counts.median())}, max {counts.max()} | imbalance ratio {counts.max() / counts.min():.1f}x")
fig, ax = plt.subplots(figsize=(9, 0.28 * NUM_CLASSES + 1)); ax.barh([c.replace("___", ": ").replace("_", " ")[:48] for c in counts.index], counts.values, color="#2E7D32")
ax.set_title("Images per class (after optional PER_CLASS cap)"); ax.set_xlabel("images"); plt.tight_layout(); plt.savefig(FIG_DIR / "class_distribution.png", dpi=120); plt.show()

# ====================================================================================================
# notebook cell 5
# ====================================================================================================
DISCLAIMER = ("Advisory only: confirm the diagnosis with a local agricultural extension officer, and follow product labels and local regulations "
              "before applying any chemical.")

# class folder name -> (cause, severity, symptoms, [actions], prevention)
_RAW = {
"Apple___Apple_scab": ("Fungus (Venturia inaequalis)", "moderate", "Olive-green to brown velvety spots on leaves and fruit; leaves may curl and drop.",
  ["Rake up and destroy fallen leaves", "Prune to open the canopy for airflow", "Apply a protectant fungicide (e.g. captan or sulfur-based) from green-tip to petal fall"], "Plant scab-resistant varieties; avoid overhead irrigation."),
"Apple___Black_rot": ("Fungus (Botryosphaeria obtusa)", "moderate", "Purple-edged leaf spots ('frog-eye'), rotting fruit and cankers on branches.",
  ["Prune out cankers and dead wood", "Remove mummified fruit from tree and ground", "Apply a labelled fungicide (e.g. captan) from petal fall through summer"], "Keep trees vigorous; sanitise pruning tools."),
"Apple___Cedar_apple_rust": ("Fungus (Gymnosporangium juniperi-virginianae)", "moderate", "Bright yellow-orange spots on leaves, later tiny tube-like structures underneath.",
  ["Remove nearby juniper / red cedar galls where practical", "Apply a protectant fungicide (e.g. myclobutanil) from pink bud to petal fall"], "Choose rust-resistant apple varieties."),
"Apple___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting weekly"], "Maintain pruning, balanced nutrition and clean-up of fallen leaves."),
"Blueberry___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting regularly"], "Maintain acidic soil (pH 4.5-5.5), mulch and good drainage."),
"Cherry_(including_sour)___Powdery_mildew": ("Fungus (Podosphaera clandestina)", "moderate", "White powdery patches on leaves, curling and distorted young leaves.",
  ["Prune for airflow and remove infected shoots", "Apply sulfur or another labelled mildew fungicide at first signs", "Avoid excess nitrogen fertiliser"], "Plant in sun with good air movement; avoid crowding."),
"Cherry_(including_sour)___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting regularly"], "Prune annually to keep the canopy open."),
"Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": ("Fungus (Cercospora zeae-maydis)", "moderate", "Rectangular tan to grey lesions running parallel to the leaf veins.",
  ["Rotate with a non-host crop and bury or manage residue", "If lesions reach the upper leaves before tasselling, apply a labelled foliar fungicide (strobilurin/triazole)"], "Use tolerant hybrids; avoid continuous maize."),
"Corn_(maize)___Common_rust_": ("Fungus (Puccinia sorghi)", "low-moderate", "Small, round, brick-red to brown pustules on both leaf surfaces.",
  ["Usually tolerated; scout for spread", "Apply a labelled fungicide only if pustules are heavy on upper leaves before silking"], "Plant resistant hybrids and plant early."),
"Corn_(maize)___Northern_Leaf_Blight": ("Fungus (Exserohilum turcicum)", "moderate-high", "Long (2.5-15 cm) grey-green, cigar-shaped lesions that turn tan.",
  ["Rotate crops and till residue", "Apply a labelled foliar fungicide around tasselling if lesions are on or above the ear leaf"], "Plant resistant hybrids; manage residue."),
"Corn_(maize)___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting weekly"], "Rotate crops and use balanced fertilisation."),
"Grape___Black_rot": ("Fungus (Guignardia bidwellii)", "high", "Brown circular leaf spots with dark borders; fruit shrivels into hard black 'mummies'.",
  ["Remove and destroy mummified berries and infected leaves", "Open the canopy (shoot thinning, leaf removal)", "Apply a labelled fungicide (e.g. mancozeb or myclobutanil) from bud break to 4-6 weeks after bloom"], "Good sanitation and canopy management every season."),
"Grape___Esca_(Black_Measles)": ("Fungal complex in the wood (trunk disease)", "high", "Tiger-stripe leaf discolouration, dark spots on berries, internal wood decay.",
  ["There is no effective cure - mark affected vines", "Prune out infected wood in dry weather and disinfect tools", "Remove and burn severely affected vines; protect pruning wounds"], "Avoid large pruning wounds; use clean planting material."),
"Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": ("Fungus (Pseudocercospora vitis)", "moderate", "Dark brown irregular spots on older leaves, early leaf drop.",
  ["Remove infected leaves", "Improve airflow and drainage", "Apply a copper-based or labelled protectant fungicide if spreading"], "Avoid overhead watering; keep the canopy open."),
"Grape___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting regularly"], "Maintain canopy management and sanitation."),
"Orange___Haunglongbing_(Citrus_greening)": ("Bacterium (Candidatus Liberibacter) spread by the Asian citrus psyllid", "very high", "Blotchy yellow mottling of leaves, lopsided bitter fruit, twig dieback.",
  ["There is no cure - report to the local agriculture authority", "Remove infected trees to protect the orchard", "Control the psyllid vector with labelled insecticides and monitoring"], "Plant certified disease-free nursery trees; scout for psyllids."),
"Peach___Bacterial_spot": ("Bacterium (Xanthomonas arboricola pv. pruni)", "moderate", "Small angular purple-brown leaf spots that drop out ('shot-hole'); pitted fruit.",
  ["Apply copper sprays early in the season (follow label limits)", "Avoid overhead irrigation", "Keep nitrogen moderate"], "Choose tolerant cultivars; plant with good airflow."),
"Peach___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting regularly"], "Annual pruning and sanitation."),
"Pepper,_bell___Bacterial_spot": ("Bacterium (Xanthomonas spp.)", "moderate-high", "Small water-soaked spots turning brown with yellow halos; raised scabby spots on fruit.",
  ["Remove and destroy badly infected plants", "Apply a copper-based bactericide (with mancozeb if the label allows)", "Do not handle plants when wet"], "Use certified seed; rotate for 2-3 years; avoid overhead irrigation."),
"Pepper,_bell___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting regularly"], "Rotate crops; use drip irrigation."),
"Potato___Early_blight": ("Fungus (Alternaria solani)", "moderate", "Dark brown spots with concentric rings ('target' pattern) on older leaves.",
  ["Remove heavily infected lower leaves", "Apply a labelled fungicide (e.g. chlorothalonil or mancozeb) at first symptoms", "Keep plants well fed and irrigated (stress makes it worse)"], "Rotate crops; use certified seed tubers; clear crop debris."),
"Potato___Late_blight": ("Oomycete (Phytophthora infestans)", "very high", "Large water-soaked dark patches with white fuzzy growth underneath in damp weather; stems blacken.",
  ["Act within days: remove and destroy infected plants (bag them - do not compost)", "Apply a protectant fungicide (chlorothalonil / mancozeb) and alternate with a systemic product as per label", "Hill up soil around tubers and delay harvest until vines are dead"], "Certified seed, destroy volunteer plants and cull piles, avoid overhead watering."),
"Potato___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting - especially in cool, wet weather"], "Rotate crops and use certified seed."),
"Raspberry___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting regularly"], "Thin canes for airflow; remove old fruiting canes."),
"Soybean___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting regularly"], "Rotate crops; use clean seed."),
"Squash___Powdery_mildew": ("Fungus (Podosphaera xanthii)", "moderate", "White powdery coating on the upper leaf surface; leaves yellow and die early.",
  ["Remove badly affected leaves", "Spray sulfur, potassium bicarbonate or neem oil at first signs", "Water at the soil level in the morning"], "Choose resistant varieties; give plants space."),
"Strawberry___Leaf_scorch": ("Fungus (Diplocarpon earlianum)", "moderate", "Many small dark purple spots that merge, giving leaves a scorched look.",
  ["Remove and destroy infected old leaves after harvest", "Avoid overhead irrigation", "Apply a labelled fungicide (e.g. captan) if severe"], "Plant resistant cultivars; renovate beds and thin for airflow."),
"Strawberry___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting regularly"], "Renew beds and mulch with straw."),
"Tomato___Bacterial_spot": ("Bacterium (Xanthomonas spp.)", "moderate-high", "Small dark greasy spots on leaves with yellow halos; rough scabby spots on fruit.",
  ["Remove infected plants/leaves", "Apply a copper-based bactericide on a labelled schedule", "Avoid working with wet plants"], "Use certified seed or transplants; rotate; use drip irrigation."),
"Tomato___Early_blight": ("Fungus (Alternaria solani)", "moderate", "Brown spots with concentric rings on lower leaves, yellowing around them.",
  ["Remove infected lower leaves", "Mulch to stop soil splash", "Apply a labelled fungicide (e.g. chlorothalonil, mancozeb or copper) every 7-10 days while conditions favour disease"], "Rotate crops; stake and prune for airflow."),
"Tomato___Late_blight": ("Oomycete (Phytophthora infestans)", "very high", "Large greasy grey-green patches, white mould underneath in humid weather, brown firm fruit rot.",
  ["Act immediately: remove and bag infected plants (do not compost)", "Apply a protectant fungicide (chlorothalonil, mancozeb or copper) before the disease spreads", "Avoid wetting foliage; improve ventilation"], "Use resistant varieties; watch the weather - it spreads fast when cool and wet."),
"Tomato___Leaf_Mold": ("Fungus (Passalora fulva)", "moderate", "Pale yellow spots on the upper leaf with olive-green mould underneath.",
  ["Lower humidity (under 85 %) and increase ventilation", "Remove infected leaves", "Apply a labelled fungicide (e.g. chlorothalonil or copper) if it spreads"], "Choose resistant varieties; space plants; avoid overhead watering."),
"Tomato___Septoria_leaf_spot": ("Fungus (Septoria lycopersici)", "moderate", "Many small round spots with dark borders and grey centres, mostly on lower leaves.",
  ["Remove infected lower leaves", "Mulch and water at the base", "Apply a labelled fungicide (chlorothalonil, mancozeb or copper) at first symptoms"], "Rotate crops 2+ years; clean up plant debris."),
"Tomato___Spider_mites Two-spotted_spider_mite": ("Pest (two-spotted spider mite) - not a pathogen", "moderate", "Fine stippling, bronzing and webbing on the underside of leaves, worse in hot dry weather.",
  ["Spray leaves (especially undersides) with water to knock mites off", "Use insecticidal soap, neem or horticultural oil; a labelled miticide only if severe", "Protect predatory mites - avoid broad-spectrum insecticides"], "Reduce dust and water stress; scout undersides of leaves weekly."),
"Tomato___Target_Spot": ("Fungus (Corynespora cassiicola)", "moderate", "Brown spots with concentric rings and yellow halos on leaves; sunken spots on fruit.",
  ["Remove infected leaves and plant debris", "Improve airflow by staking and pruning", "Apply a labelled fungicide (e.g. chlorothalonil or azoxystrobin)"], "Rotate crops; avoid overhead irrigation."),
"Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Virus (begomovirus) spread by whiteflies", "high", "Upward-curling, yellowing, stunted leaves; poor fruit set.",
  ["There is no cure - remove and destroy infected plants", "Control whiteflies (yellow sticky traps, insecticidal soap, insect-proof nets)", "Remove weeds that host whiteflies"], "Use resistant varieties and reflective mulch; protect seedlings with nets."),
"Tomato___Tomato_mosaic_virus": ("Virus (ToMV) - spreads by contact, tools and seed", "high", "Mottled light and dark green leaves, distorted fern-like leaves, stunting.",
  ["There is no cure - remove and destroy infected plants", "Disinfect tools and wash hands (do not handle tobacco before touching plants)", "Control weeds around the plot"], "Use certified virus-free seed and resistant varieties; rotate crops."),
"Tomato___healthy": (None, "none", "No visible signs of disease.", ["No treatment needed", "Keep scouting weekly"], "Rotate crops, stake plants and water at the base."),
}


def _pretty(folder):
    crop, _, cond = folder.partition("___")
    crop = crop.replace("_(including_sour)", "").replace("_(maize)", "").replace(",_bell", " (bell)").replace("_", " ").strip()
    cond = cond.replace("_(Black_Measles)", " (Black Measles)").replace("_(Citrus_greening)", " (Citrus greening)").replace("_(Isariopsis_Leaf_Spot)", " (Isariopsis)")
    cond = cond.replace("Cercospora_leaf_spot Gray_leaf_spot", "Gray leaf spot (Cercospora)").replace("Spider_mites Two-spotted_spider_mite", "Spider mites (two-spotted)").replace("Tomato_Yellow_Leaf_Curl_Virus", "Yellow Leaf Curl Virus").replace("Tomato_mosaic_virus", "Mosaic virus")
    cond = cond.replace("Haunglongbing", "Huanglongbing").replace("_", " ").strip()
    return crop, (cond[:1].upper() + cond[1:]) if cond else "healthy"


def build_advice():
    out = {}
    for k, (cause, sev, sym, act, prev) in _RAW.items():
        crop, cond = _pretty(k)
        out[k] = dict(crop=crop, condition="Healthy" if cond.lower() == "healthy" else cond, healthy=cause is None, cause=cause, severity=sev, symptoms=sym, actions=act, prevention=prev,
                      headline=f"{crop} is healthy" if cause is None else f"Detected: {crop} {cond}")
    return out



ADVICE = build_advice()
def _norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())
_by_norm = {_norm(k): k for k in ADVICE}
KEY = {c: _by_norm.get(_norm(c)) for c in classes}                    # folder name -> knowledge-base key
def info(c): return ADVICE.get(KEY[c])
def nice(c): a = info(c); return f"{a['crop']}: {a['condition']}" if a else c.replace("___", ": ").replace("_", " ")
def short(c): return nice(c)[:40]
unmatched = [c for c in classes if KEY[c] is None]
print(f"Knowledge-base entry found for {NUM_CLASSES - len(unmatched)}/{NUM_CLASSES} classes" + (f"; no entry for {unmatched} (a generic message is used)" if unmatched else ""))
display(pd.DataFrame({"folder": classes, "clean name": [nice(c) for c in classes]}).head(8))

# ====================================================================================================
# notebook cell 6
# ====================================================================================================
cols = 7; rows_ = math.ceil(NUM_CLASSES / cols)
fig, axes = plt.subplots(rows_, cols, figsize=(2.3 * cols, 2.5 * rows_))
for ax, c in zip(axes.ravel(), classes):
    ax.imshow(Image.open(clean[clean.label == c].iloc[0]["path"]).convert("RGB")); ax.set_title(nice(c)[:30], fontsize=7); ax.axis("off")
for ax in axes.ravel()[NUM_CLASSES:]: ax.axis("off")
plt.tight_layout(); plt.savefig(FIG_DIR / "samples.png", dpi=110); plt.show()

# ====================================================================================================
# notebook cell 7
# ====================================================================================================
def make_splits(df, val=0.15, test=0.15, seed=SEED):
    tr, te = train_test_split(df, test_size=test, stratify=df["y"], random_state=seed)
    tr, va = train_test_split(tr, test_size=val / (1 - test), stratify=tr["y"], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)

train_df, val_df, test_df = make_splits(clean)
print({k: len(v) for k, v in {"train": train_df, "val": val_df, "test": test_df}.items()})
pd.concat([train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")]).drop(columns=["md5"]).to_csv(RUN_DIR / "split_manifest.csv", index=False)
cnt = np.bincount(train_df["y"], minlength=NUM_CLASSES); imbalance = cnt.max() / cnt.min()
class_weights = torch.tensor(len(train_df) / (NUM_CLASSES * cnt), dtype=torch.float32) if imbalance > 1.5 else None
print(f"train imbalance ratio {imbalance:.1f}x ->", "class-weighted loss is used" if class_weights is not None else "classes are balanced: no re-weighting needed")

# ====================================================================================================
# notebook cell 8
# ====================================================================================================
train_tf = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.70, 1.0), ratio=(0.9, 1.1)),          # zoom / crop
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),                            # flips
    T.RandomRotation(25),                                                        # rotation
    T.ColorJitter(brightness=0.30, contrast=0.20, saturation=0.20, hue=0.02),    # brightness etc.
    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
eval_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

class LeafDataset(Dataset):
    def __init__(self, df, tf): self.p, self.y, self.tf = df["path"].tolist(), df["y"].tolist(), tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]       # .convert -> always 3 channels

def denorm(x):
    return (x * torch.tensor(IMAGENET_STD).view(3, 1, 1) + torch.tensor(IMAGENET_MEAN).view(3, 1, 1)).clamp(0, 1)

# original vs 5 augmented versions of the same leaf
img = Image.open(train_df.iloc[0]["path"]).convert("RGB"); fig, ax = plt.subplots(2, 4, figsize=(13, 6.6))
ax[0, 0].imshow(img.resize((IMG_SIZE, IMG_SIZE))); ax[0, 0].set_title("original (resized)")
for a in ax.ravel()[1:]: a.imshow(denorm(train_tf(img)).permute(1, 2, 0)); a.set_title("augmented")
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(FIG_DIR / "augmentation.png", dpi=110); plt.show()

NW = 0 if SMOKE_TEST else min(8, os.cpu_count() or 2)
def loader(df, tf, shuffle): return DataLoader(LeafDataset(df, tf), batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NW, pin_memory=DEVICE == "cuda", persistent_workers=NW > 0)
train_dl, val_dl, test_dl = loader(train_df, train_tf, True), loader(val_df, eval_tf, False), loader(test_df, eval_tf, False)
xb, yb = next(iter(train_dl)); print("one batch:", tuple(xb.shape), "pixel range after normalisation:", round(xb.min().item(), 2), "to", round(xb.max().item(), 2))

# ====================================================================================================
# notebook cell 9
# ====================================================================================================
class BaselineCNN(nn.Module):
    """Baseline: 5 x (Conv3x3 - BatchNorm - ReLU - MaxPool) -> global average pooling -> dropout -> linear. Trained from scratch."""
    def __init__(self, n_classes, widths=(32, 64, 128, 256, 512), drop=0.3):
        super().__init__(); layers, c = [], 3
        for w in widths: layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True), nn.MaxPool2d(2)]; c = w
        self.features, self.drop, self.classifier = nn.Sequential(*layers), nn.Dropout(drop), nn.Linear(c, n_classes)
    def forward_features(self, x): return self.features(x)
    def forward_head(self, f): return self.classifier(self.drop(f.mean((2, 3))))
    def get_classifier(self): return self.classifier
    def forward(self, x): return self.forward_head(self.forward_features(x))

def build_transfer(name, n_classes, drop=0.2):
    """ImageNet-pre-trained backbone from timm with a new classifier. (Offline? put weights in $PD_WEIGHTS_DIR/<name>.pt)"""
    local = Path(os.environ.get("PD_WEIGHTS_DIR", "/nonexistent")) / f"{name}.pt"
    if local.exists(): m = timm.create_model(name, pretrained=False); m.load_state_dict(torch.load(local, map_location="cpu", weights_only=True))
    else:
        try: m = timm.create_model(name, pretrained=True)
        except Exception as e: raise RuntimeError("Could not download the pre-trained weights. On Kaggle switch Internet ON in the notebook settings (right-hand panel), then re-run.") from e
    m.reset_classifier(n_classes, global_pool="avg")
    if hasattr(m, "drop_rate"): m.drop_rate = drop
    return m

def get_stages(m):
    """Ordered module groups (stem ... classifier) for gradual unfreezing."""
    if isinstance(m, BaselineCNN): return [m.features[i:i + 4] for i in range(0, len(m.features), 4)] + [m.classifier]
    if hasattr(m, "blocks"):
        head = nn.ModuleList([x for x in (getattr(m, "conv_head", None), getattr(m, "bn2", None)) if x is not None])
        return [nn.ModuleList([m.conv_stem, m.bn1])] + list(m.blocks) + [head, m.get_classifier()]
    if hasattr(m, "layer4"): return [nn.ModuleList([m.conv1, m.bn1]), m.layer1, m.layer2, m.layer3, m.layer4, m.get_classifier()]
    raise ValueError("unsupported backbone")

def set_trainable(m, unfreeze):
    """'head' = classifier only | int n = classifier + the n stages before it | 'all'. Frozen BatchNorm layers stay in eval mode (see run_epoch)."""
    st = get_stages(m); n = len(st); k = {"head": 1, "all": n}[unfreeze] if not isinstance(unfreeze, int) else unfreeze + 1
    for i, s in enumerate(st):
        for p in s.parameters(): p.requires_grad = i >= n - k
    return sum(p.numel() for p in m.parameters() if p.requires_grad), sum(p.numel() for p in m.parameters())

def freeze_bn(m):
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in mod.parameters()): mod.eval()

@torch.no_grad()
def predict(model, dl):
    """Returns (softmax probabilities, true labels) for a DataLoader."""
    model.eval().to(DEVICE); P, Y = [], []
    for x, y in dl:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP): o = model(x.to(DEVICE, non_blocking=True))
        P.append(torch.softmax(o.float(), 1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()

class AmpWrap(nn.Module):
    """Applies mixed precision INSIDE forward, so it also works on the worker threads of nn.DataParallel."""
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP): return self.m(x)

def run_epoch(model, dl, opt, sched, scaler, crit):
    model.train(); freeze_bn(model); tl = ta = n = 0
    for x, y in dl:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP): out = model(x); loss = crit(out.float(), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tl += loss.item() * len(y); ta += (out.argmax(1) == y).sum().item(); n += len(y)
    return tl / n, ta / n

def fit(model, tag, stages):
    """Train through `stages` (list of dicts: name, epochs, lr, unfreeze). Keeps the best-on-validation weights in RUN_DIR/<tag>.pt.
       If that file already exists (and FORCE_RETRAIN is False) training is skipped - handy after a disconnect."""
    ckpt, hp = RUN_DIR / f"{tag}.pt", RUN_DIR / f"{tag}_history.json"
    if ckpt.exists() and hp.exists() and not FORCE_RETRAIN:
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)); print(f"[{tag}] loaded finished checkpoint (set FORCE_RETRAIN=True to retrain)"); return model.to(DEVICE), pd.DataFrame(json.loads(hp.read_text()))
    model.to(DEVICE); hist, best = [], -1.0
    multi = USE_MULTI_GPU and DEVICE == "cuda" and torch.cuda.device_count() > 1
    train_net = nn.DataParallel(AmpWrap(model)) if multi else model            # parameters are shared with `model`, so checkpoints/eval use `model`
    if multi: print(f"[{tag}] training on {torch.cuda.device_count()} GPUs (DataParallel), global batch {BATCH_SIZE}")
    crit = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE) if class_weights is not None else None, label_smoothing=0.1)
    for st in stages:
        ntr, nall = set_trainable(model, st["unfreeze"]); params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=st["lr"], weight_decay=st.get("wd", 1e-4))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=st["lr"], total_steps=len(train_dl) * st["epochs"], pct_start=0.15)
        try: scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
        except Exception: scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
        print(f"[{tag}] stage '{st['name']}': {ntr:,} / {nall:,} trainable parameters, lr {st['lr']}, {st['epochs']} epochs")
        for ep in range(1, st["epochs"] + 1):
            t0 = time.time(); trl, tra = run_epoch(train_net, train_dl, opt, sched, scaler, crit)
            p, y = predict(model, val_dl); va = float((p.argmax(1) == y).mean()); vl = float(-np.log(p[np.arange(len(y)), y] + 1e-9).mean())
            hist.append(dict(stage=st["name"], epoch=len(hist) + 1, train_loss=trl, train_acc=tra, val_loss=vl, val_acc=va))
            if va >= best: best = va; torch.save(model.state_dict(), ckpt)
            print(f"   epoch {ep:2d}/{st['epochs']}  train loss {trl:.3f} acc {tra:.3f} | val loss {vl:.3f} acc {va:.3f} | {time.time() - t0:.0f}s" + ("  *best*" if va == best else ""))
    hp.write_text(json.dumps(hist)); model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)); return model.to(DEVICE), pd.DataFrame(hist)

def plot_history(h, title, path=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); x = h["epoch"]
    ax[0].plot(x, h["train_loss"], "--", label="train"); ax[0].plot(x, h["val_loss"], "-o", label="validation"); ax[0].set_title(f"{title} - loss")
    ax[1].plot(x, h["train_acc"], "--", label="train"); ax[1].plot(x, h["val_acc"], "-o", label="validation"); ax[1].set_title(f"{title} - accuracy"); ax[1].set_ylim(0, 1.02)
    for s in h["stage"].unique()[1:]: [a.axvline(h[h.stage == s]["epoch"].min() - .5, color="gray", ls=":") for a in ax]
    for a in ax: a.set_xlabel("epoch"); a.legend()
    plt.tight_layout()
    if path: plt.savefig(path, dpi=120)
    plt.show()

# ====================================================================================================
# notebook cell 10
# ====================================================================================================
torch.manual_seed(SEED)
baseline, hist_base = fit(BaselineCNN(NUM_CLASSES), "baseline_cnn", [dict(name="baseline", epochs=EPOCHS_BASELINE, lr=LR_BASELINE, unfreeze="all", wd=1e-3)])
plot_history(hist_base, "Baseline CNN", FIG_DIR / "history_baseline.png")
print(f"Baseline CNN: best validation accuracy {hist_base['val_acc'].max():.4f}")

# ====================================================================================================
# notebook cell 11
# ====================================================================================================
transfer, hist_tr = {}, {}
for name in BACKBONES:
    torch.manual_seed(SEED)
    stages = [dict(name="1-head-only", epochs=EPOCHS_HEAD, lr=LR_HEAD, unfreeze="head"), dict(name="2-fine-tune", epochs=EPOCHS_FT, lr=LR_FT, unfreeze=UNFREEZE_LAST)]
    transfer[name], hist_tr[name] = fit(build_transfer(name, NUM_CLASSES), name, stages)
    plot_history(hist_tr[name], name, FIG_DIR / f"history_{name}.png")
    print(f"{name}: best validation accuracy {hist_tr[name]['val_acc'].max():.4f}\n")

# ====================================================================================================
# notebook cell 12
# ====================================================================================================
models = {"Baseline CNN (scratch)": baseline, **{f"{n} (transfer)": m for n, m in transfer.items()}}
val_scores = {}
for k, m in models.items():
    p, y = predict(m, val_dl); val_scores[k] = float((p.argmax(1) == y).mean())
display(pd.Series(val_scores, name="validation accuracy").sort_values(ascending=False).to_frame())
FINAL_NAME = max([k for k in models if "transfer" in k], key=val_scores.get); final_model = models[FINAL_NAME]
print("Final model:", FINAL_NAME)

# ====================================================================================================
# notebook cell 13
# ====================================================================================================
def metrics(p, y):
    pred = p.argmax(1); pm, rm, fm, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0); pw, rw, fw, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), top3_accuracy=float(np.mean([yi in np.argsort(-pi)[:3] for pi, yi in zip(p, y)])), precision_macro=pm, recall_macro=rm, f1_macro=fm, precision_weighted=pw, recall_weighted=rw, f1_weighted=fw)

test_probs, rows = {}, {}
for k, m in models.items():
    p, y_test = predict(m, test_dl); test_probs[k] = p; rows[k] = metrics(p, y_test)
comparison = pd.DataFrame(rows).T.round(4); display(comparison.sort_values("accuracy", ascending=False))
acc = comparison.loc[FINAL_NAME, "accuracy"]
print(f"\nFinal model '{FINAL_NAME}' test accuracy = {acc:.2%}  ->  brief requirement (> 90 %): {'MET' if acc > 0.90 else 'NOT MET - train longer / use more data (PER_CLASS=None)'}")
comparison.to_csv(RUN_DIR / "model_comparison.csv")

# ====================================================================================================
# notebook cell 14
# ====================================================================================================
# Classification report (per class) for the final model
p_final = test_probs[FINAL_NAME]; pred = p_final.argmax(1)
report = pd.DataFrame(classification_report(y_test, pred, target_names=[short(c) for c in classes], output_dict=True, zero_division=0)).T
display(report.round(3)); report.to_csv(RUN_DIR / "classification_report.csv")

# ====================================================================================================
# notebook cell 15
# ====================================================================================================
# Confusion matrix (row-normalised) and the weakest classes
cm = confusion_matrix(y_test, pred, labels=range(NUM_CLASSES)); cmn = cm / cm.sum(1, keepdims=True).clip(1)
fig, ax = plt.subplots(figsize=(15, 12.5)); sns.heatmap(cmn, cmap="Greens", ax=ax, vmin=0, vmax=1, xticklabels=[short(c) for c in classes], yticklabels=[short(c) for c in classes], cbar_kws={"label": "share of true class"}, linewidths=.2, linecolor="#eee")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix - {FINAL_NAME} - test set"); plt.xticks(rotation=90, fontsize=8); plt.yticks(fontsize=8); plt.tight_layout(); plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=130); plt.show()

conf = sorted([(short(classes[i]), short(classes[j]), int(cm[i, j])) for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j and cm[i, j] > 0], key=lambda r: -r[2])[:8]
print("Most frequent confusions:"); display(pd.DataFrame(conf, columns=["true class", "predicted as", "images"]) if conf else pd.DataFrame({"result": ["no misclassified images"]}))
f1 = report.iloc[:NUM_CLASSES]["f1-score"].sort_values(); fig, ax = plt.subplots(figsize=(8, 5)); ax.barh(f1.index[:12], f1.values[:12], color="#C62828"); ax.set_xlim(0, 1.02); ax.set_title("12 weakest classes by F1-score"); plt.tight_layout(); plt.savefig(FIG_DIR / "weakest_classes.png", dpi=120); plt.show()

# ====================================================================================================
# notebook cell 16
# ====================================================================================================
# Baseline vs transfer learning on the test set
ax = comparison[["accuracy", "precision_macro", "recall_macro", "f1_macro"]].plot(kind="bar", figsize=(11, 4.2), rot=10, width=.8); ax.set_ylim(0, 1.05); ax.set_title("Test-set metrics by model")
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=7)
plt.tight_layout(); plt.savefig(FIG_DIR / "model_comparison.png", dpi=120); plt.show()

# ====================================================================================================
# notebook cell 17
# ====================================================================================================
from matplotlib import cm as mpl_cm

def grad_cam(model, x, class_idx=None):
    """x: (1,3,H,W) normalised tensor. Returns (cam in [0,1], predicted class, probability)."""
    model.eval()
    with torch.enable_grad():
        feats = model.forward_features(x).detach().requires_grad_(True); logits = model.forward_head(feats)
        c = int(logits.argmax(1)) if class_idx is None else class_idx
        grads = torch.autograd.grad(logits[0, c], feats)[0]
    cam = F.relu((grads.mean((2, 3), keepdim=True) * feats).sum(1))[0].detach().cpu()
    return (cam / (cam.max() + 1e-8)).numpy(), c, float(torch.softmax(logits, 1)[0, c])

def overlay(img, cam, alpha=0.45):
    h = Image.fromarray((cam * 255).astype("uint8")).resize(img.size, Image.BILINEAR)
    return Image.blend(img.convert("RGB"), Image.fromarray((mpl_cm.jet(np.asarray(h) / 255.0)[..., :3] * 255).astype("uint8")), alpha)

gm = final_model.to(DEVICE).eval(); rng = np.random.RandomState(SEED)
ok_idx = rng.choice(np.where(pred == y_test)[0], min(6, int((pred == y_test).sum())), replace=False); bad_idx = np.where(pred != y_test)[0][:3]
show = list(ok_idx) + list(bad_idx); fig, axes = plt.subplots(2, len(show), figsize=(2.6 * len(show), 5.6))
for j, i in enumerate(show):
    im = Image.open(test_df.iloc[i]["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE)); x = eval_tf(im).unsqueeze(0).to(DEVICE); cam, c, pr = grad_cam(gm, x)
    axes[0, j].imshow(im); axes[0, j].set_title(f"true: {short(classes[y_test[i]])[:22]}", fontsize=7); axes[1, j].imshow(overlay(im, cam))
    axes[1, j].set_title(f"pred: {short(classes[c])[:22]}\n{pr:.0%}", fontsize=7, color="green" if c == y_test[i] else "red")
for a in axes.ravel(): a.axis("off")
plt.suptitle("Grad-CAM: top row = leaf, bottom row = model attention (green title = correct, red = wrong)"); plt.tight_layout(); plt.savefig(FIG_DIR / "gradcam.png", dpi=120); plt.show()

# ====================================================================================================
# notebook cell 18
# ====================================================================================================
@torch.no_grad()
def latency_ms(model, device, n=40):
    m = model.to(device).eval(); x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    for _ in range(5): m(x)
    ts = []
    for _ in range(n):
        if device == "cuda": torch.cuda.synchronize()
        s = time.perf_counter(); m(x)
        if device == "cuda": torch.cuda.synchronize()
        ts.append((time.perf_counter() - s) * 1000)
    return float(np.mean(ts)), float(np.percentile(ts, 95))

sysrows = []
for k, m in models.items():
    cpu_m, cpu_p = latency_ms(m, "cpu", 20); row = {"model": k, "parameters (M)": sum(p.numel() for p in m.parameters()) / 1e6, "size (MB, fp32)": sum(p.numel() for p in m.parameters()) * 4 / 1e6, "CPU latency mean (ms)": cpu_m, "CPU latency p95 (ms)": cpu_p}
    if DEVICE == "cuda": row["GPU latency mean (ms)"] = latency_ms(m, "cuda")[0]
    sysrows.append(row)
system_df = pd.DataFrame(sysrows).set_index("model").round(2); display(system_df); system_df.to_csv(RUN_DIR / "system_metrics.csv")
final_model.to(DEVICE);

# ====================================================================================================
# notebook cell 19
# ====================================================================================================
def recommendation_text(folder):
    a = info(folder)
    if a is None: return f"Detected: {nice(folder)} (no recommendation in the knowledge base)"
    return a["headline"] + (" - no action needed, keep monitoring." if a["healthy"] else " -> Suggested action: " + a["actions"][0] + ".")

def diagnose(image, model=None, top_k=3):
    """Full pipeline for one leaf photo (PIL image or file path): prediction, confidence, recommendation and Grad-CAM overlay."""
    model = (model or final_model).to(DEVICE).eval(); im = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
    x = eval_tf(im.resize((IMG_SIZE, IMG_SIZE))).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): probs = torch.softmax(model(x), 1)[0].cpu().numpy()
    order = np.argsort(-probs)[:top_k]; c = int(order[0]); cam, _, _ = grad_cam(model, x, c); a = info(classes[c])
    text = recommendation_text(classes[c]) if probs[c] >= CONF_THRESHOLD else "Uncertain - the model is not confident. Retake the photo (single leaf, good light, plain background) or ask an expert."
    return dict(label=classes[c], confidence=float(probs[c]), top=[(classes[i], float(probs[i])) for i in order], recommendation=text, details=a, heatmap=overlay(im.resize((IMG_SIZE, IMG_SIZE)), cam))

# demo on 4 random test images
fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
for ax, i in zip(axes, np.random.RandomState(1).choice(len(test_df), 4, replace=False)):
    r = diagnose(test_df.iloc[i]["path"]); ax.imshow(r["heatmap"]); ax.axis("off")
    ax.set_title(f"{short(r['label'])[:30]}  ({r['confidence']:.0%})\n" + "\n".join(__import__("textwrap").wrap(r["recommendation"], 42)[:4]), fontsize=7, loc="left")
plt.tight_layout(); plt.savefig(FIG_DIR / "demo_predictions.png", dpi=120); plt.show()

# ====================================================================================================
# notebook cell 20
# ====================================================================================================
if ON_COLAB and not SMOKE_TEST:
    from google.colab import files
    up = files.upload()
    for fn in up:
        r = diagnose(fn); plt.figure(figsize=(4, 4)); plt.imshow(r["heatmap"]); plt.axis("off"); plt.title(f"{r['confidence']:.0%}"); plt.show()
        print(r["recommendation"]); print("Top 3:", [(short(c), f"{p:.0%}") for c, p in r["top"]])
else:
    print("Skipped (Colab only). Use diagnose('path/to/leaf.jpg') instead.")

# ====================================================================================================
# notebook cell 21
# ====================================================================================================
class DeployNet(nn.Module):
    """RGB image in [0,1] (N,3,H,W) -> (logits, class-activation maps for all classes). Normalisation happens inside the graph."""
    def __init__(self, m):
        super().__init__(); self.m = m.eval(); self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
    def forward(self, x):
        f = self.m.forward_features((x - self.mean) / self.std); w = self.m.get_classifier().weight
        return self.m.forward_head(f), F.conv2d(f, w[:, :, None, None])

OUT = WORK / "plant_disease_artifacts"; shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir()
cpu_model = final_model.to("cpu").eval(); torch.save(cpu_model.state_dict(), OUT / "plant_disease_model.pt")
net = DeployNet(cpu_model).eval(); torch.onnx.export(net, torch.rand(1, 3, IMG_SIZE, IMG_SIZE), str(OUT / "plant_disease_model.onnx"), input_names=["image"], output_names=["logits", "cam"],
                                                     opset_version=17, dynamo=False, dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "cam": {0: "batch"}})
import onnxruntime as ort
sess = ort.InferenceSession(str(OUT / "plant_disease_model.onnx"), providers=["CPUExecutionProvider"]); xt = torch.rand(4, 3, IMG_SIZE, IMG_SIZE)
with torch.no_grad(): tl, tc = net(xt)
ol, oc = sess.run(None, {"image": xt.numpy()})
print(f"ONNX vs PyTorch max difference: logits {np.abs(tl.numpy() - ol).max():.2e}, CAM {np.abs(tc.numpy() - oc).max():.2e}  (should be ~1e-5)")

# Grad-CAM == normalised ReLU(CAM) for this head (numerical check on one test image)
im = Image.open(test_df.iloc[0]["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE)); x = eval_tf(im).unsqueeze(0); gc, c, _ = grad_cam(cpu_model, x)
with torch.no_grad(): _, camall = net(torch.from_numpy(np.asarray(im, dtype="float32") / 255).permute(2, 0, 1).unsqueeze(0))
cam_c = F.relu(camall[0, c]).numpy(); cam_c = cam_c / (cam_c.max() + 1e-8); print(f"Grad-CAM vs ReLU(CAM) max difference: {np.abs(gc - cam_c).max():.2e}")
print("ONNX size: %.1f MB" % (os.path.getsize(OUT / "plant_disease_model.onnx") / 1e6))

# ====================================================================================================
# notebook cell 22
# ====================================================================================================
# Metrics, class names, advice, figures -> one zip
(OUT / "class_names.json").write_text(json.dumps(classes, indent=1)); (OUT / "advice.json").write_text(json.dumps(ADVICE, indent=1, ensure_ascii=False))
class_info = [dict(index=i, folder=c, name=nice(c), **(info(c) or dict(crop=c, condition=c, healthy=False, cause=None, severity="unknown", symptoms="", actions=["Consult a local expert."], prevention="", headline=f"Detected: {c}"))) for i, c in enumerate(classes)]
(OUT / "class_info.json").write_text(json.dumps(class_info, indent=1, ensure_ascii=False))          # one entry per model output, in order - used by the apps
final_row = comparison.loc[FINAL_NAME].to_dict()
(OUT / "metrics.json").write_text(json.dumps(dict(final_model=FINAL_NAME, backbone=FINAL_NAME.split(" ")[0], img_size=IMG_SIZE, num_classes=NUM_CLASSES, confidence_threshold=CONF_THRESHOLD,
    images=dict(train=len(train_df), val=len(val_df), test=len(test_df)), per_class_cap=PER_CLASS, test_metrics=final_row, all_models=comparison.to_dict("index"),
    system=system_df.loc[FINAL_NAME].to_dict(), validation_accuracy=val_scores), indent=2))
(OUT / "figures").mkdir(); [shutil.copy(f, OUT / "figures" / f.name) for f in FIG_DIR.glob("*.png")]
for f in ("model_comparison.csv", "classification_report.csv", "system_metrics.csv", "split_manifest.csv"): shutil.copy(RUN_DIR / f, OUT / f)
zip_path = shutil.make_archive(str(WORK / "plant_disease_artifacts"), "zip", OUT); print("Created", zip_path, f"({os.path.getsize(zip_path) / 1e6:.1f} MB)"); print(sorted(p.name for p in OUT.iterdir()))

# ====================================================================================================
# notebook cell 23
# ====================================================================================================
if ON_COLAB and not SMOKE_TEST:
    from google.colab import files; files.download(zip_path)       # downloads plant_disease_artifacts.zip to your computer
else:
    print("Kaggle: open the 'Output' tab of this notebook and download plant_disease_artifacts.zip" if ON_KAGGLE else f"Artifacts are in {zip_path}")
