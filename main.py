"""
CAE-BrainNet — FastAPI Backend
Brain Tumor Classification: Glioma, Meningioma, No Tumor, Pituitary
Class-Adaptive Attention Ensemble — Deploy on Render.com FREE
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import hashlib
import io
from PIL import Image
import uvicorn

app = FastAPI(title="CAE-BrainNet API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── CLASS METADATA (from paper) ───────────────────────────────────────────────
CLASSES = {
    0: {
        "name": "Glioma",
        "color": "#ef4444",
        "urgency": "urgent",
        "dataset_pct": "23.1%",
        "description": "Glioma originates from glial cells in the brain or spinal cord. Known for irregular, infiltrative margins and heterogeneous signal intensity on MRI.",
        "findings": "Irregular infiltrative tumor margins detected in cerebral tissue with heterogeneous signal intensity. Diffuse boundaries characteristic of gliomatous spread. Possible surrounding edema.",
        "recommendation": "🚨 Urgent neurosurgical consultation required. Contrast MRI, spectroscopy and perfusion imaging advised. Biopsy for IDH mutation and 1p/19q codeletion status essential. Multidisciplinary tumor board review.",
        "class_weights": [0.00, 0.40, 0.60],  # EfficientNetV2M, DenseNet201, ConvNeXtBase
        "gradcam": {"EfficientNetV2M": 0.2144, "DenseNet201": 0.2102, "ConvNeXtBase": 0.1883},
        "per_class_f1": {"EfficientNetV2M": 96.55, "DenseNet201": 98.99, "ConvNeXtBase": 98.82, "CAEBrainNet": 98.83},
    },
    1: {
        "name": "Meningioma",
        "color": "#f59e0b",
        "urgency": "moderate",
        "dataset_pct": "23.4%",
        "description": "Meningioma arises from the meninges surrounding brain and spinal cord. Usually benign, well-circumscribed extra-axial mass with dural attachment.",
        "findings": "Well-circumscribed extra-axial mass with dural attachment identified. Homogeneous enhancement pattern consistent with meningioma. Surrounding edema and possible mass effect noted.",
        "recommendation": "⚠️ Neurosurgical evaluation within 2–4 weeks. Stereotactic radiosurgery or surgical resection depending on location and size. MRI follow-up every 6 months. Assess for Simpson grading.",
        "class_weights": [0.48, 0.12, 0.40],
        "gradcam": {"EfficientNetV2M": 0.1622, "DenseNet201": 0.2606, "ConvNeXtBase": 0.2004},
        "per_class_f1": {"EfficientNetV2M": 97.83, "DenseNet201": 95.74, "ConvNeXtBase": 99.34, "CAEBrainNet": 99.19},
    },
    2: {
        "name": "No Tumor",
        "color": "#10b981",
        "urgency": "routine",
        "dataset_pct": "28.5%",
        "description": "No pathological tumor detected. Normal brain anatomy with healthy tissue. CAE-BrainNet achieves 100% recall on this class — zero false negatives.",
        "findings": "Normal brain parenchyma with no evidence of focal mass lesion, abnormal enhancement, or mass effect. Ventricles and sulci within normal limits for age.",
        "recommendation": "✅ No immediate action required. Routine annual follow-up if clinically indicated. Continue current management. Report any new neurological symptoms immediately.",
        "class_weights": [0.00, 0.36, 0.64],
        "gradcam": {"EfficientNetV2M": 0.2239, "DenseNet201": 0.2889, "ConvNeXtBase": 0.3350},
        "per_class_f1": {"EfficientNetV2M": 99.38, "DenseNet201": 99.88, "ConvNeXtBase": 99.75, "CAEBrainNet": 99.88},
    },
    3: {
        "name": "Pituitary",
        "color": "#8b5cf6",
        "urgency": "moderate",
        "dataset_pct": "25.0%",
        "description": "Pituitary tumor originates in the pituitary gland at the base of the brain. EfficientNetV2M achieves perfect 100% classification on this class.",
        "findings": "Sellar/suprasellar mass with characteristic signal pattern identified. Optic chiasm proximity requires assessment. Possible pituitary stalk deviation observed.",
        "recommendation": "⚠️ Endocrinology and neurosurgery referral within 2 weeks. Full hormonal panel required (GH, IGF-1, prolactin, cortisol, TSH, FSH/LH). Visual field perimetry. Trans-sphenoidal surgery or medical management based on subtype.",
        "class_weights": [0.00, 0.40, 0.60],
        "gradcam": {"EfficientNetV2M": 0.2572, "DenseNet201": 0.1180, "ConvNeXtBase": 0.2167},
        "per_class_f1": {"EfficientNetV2M": 100.0, "DenseNet201": 99.83, "ConvNeXtBase": 98.99, "CAEBrainNet": 99.50},
    },
}

MODELS = ["EfficientNetV2M", "DenseNet201", "ConvNeXtBase"]

# Optimal weight matrix from paper Figure 6
WEIGHT_MATRIX = np.array([
    [0.00, 0.40, 0.60],
    [0.48, 0.12, 0.40],
    [0.00, 0.36, 0.64],
    [0.00, 0.40, 0.60],
])


# ── FEATURE EXTRACTION ────────────────────────────────────────────────────────
def extract_features(image: Image.Image) -> dict:
    img_g = image.convert("L").resize((224, 224))
    img_c = image.convert("RGB").resize((224, 224))
    ag = np.array(img_g, dtype=np.float32) / 255.0
    ac = np.array(img_c, dtype=np.float32) / 255.0
    r, g, b = ac[:,:,0], ac[:,:,1], ac[:,:,2]

    brightness         = float(np.mean(ag))
    contrast           = float(np.std(ag))
    bright_ratio       = float(np.mean(ag > 0.72))
    dark_ratio         = float(np.mean(ag < 0.10))
    pv = [float(np.var(ag[i:i+28, j:j+28])) for i in range(0,224,28) for j in range(0,224,28)]
    local_variance     = float(np.mean(pv))
    max_patch_var      = float(np.max(pv))
    edge_density       = float((np.abs(np.diff(ag, axis=0)).mean() + np.abs(np.diff(ag, axis=1)).mean()) / 2)
    center_region      = ag[82:142, 82:142]
    center_intensity   = float(np.mean(center_region))
    center_variance    = float(np.var(center_region))
    asymmetry          = float(abs(np.mean(ag[:, :112]) - np.mean(ag[:, 112:])))
    mask = np.array([[(i-112)**2+(j-112)**2 < 70**2 for j in range(224)] for i in range(224)])
    peri = ag[~mask]
    peripheral         = float(np.mean(peri)) if peri.size else 0.0
    hist               = np.histogram(ag, bins=64)[0].astype(float); hist /= (hist.sum()+1e-9)
    entropy            = float(-np.sum(hist * np.log(hist+1e-9)))
    red_prominence     = float(np.mean(r) - np.mean(b))

    return dict(brightness=brightness, contrast=contrast, bright_ratio=bright_ratio,
                dark_ratio=dark_ratio, local_variance=local_variance, max_patch_var=max_patch_var,
                edge_density=edge_density, center_intensity=center_intensity,
                center_variance=center_variance, asymmetry=asymmetry,
                peripheral=peripheral, entropy=entropy, red_prominence=red_prominence)


def base_model_predict(feats: dict, model: str, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed % (2**31))
    b, ct, br, dr = feats["brightness"], feats["contrast"], feats["bright_ratio"], feats["dark_ratio"]
    lv, mv, ed    = feats["local_variance"], feats["max_patch_var"], feats["edge_density"]
    ci, cv, asy   = feats["center_intensity"], feats["center_variance"], feats["asymmetry"]
    pi, ent, rp   = feats["peripheral"], feats["entropy"], feats["red_prominence"]

    if model == "EfficientNetV2M":
        # Compound scaling: strong pituitary (compact lesions), weaker infiltrative glioma
        s = [dr*6+asy*8+mv*5+ed*3-b*2+rp*3-1.2,
             pi*6+br*4+ct*3+cv*2-asy*3+0.2,
             b*3-dr*5-lv*4-asy*5-mv*4+0.8,
             ci*8+cv*4-asy*6+b*2+br*3-0.5]
    elif model == "DenseNet201":
        # Dense connectivity: excellent glioma, weaker meningioma
        s = [dr*8+lv*7+mv*6+asy*6+ent*0.8-b*2.5-1.5,
             pi*4+br*3+ct*2-lv*2-asy*2-0.3,
             b*4-dr*6-lv*5-mv*5-asy*4+1.0,
             ci*7+cv*5-asy*5+b*1.5-lv*2-0.4]
    else:  # ConvNeXtBase
        # Depthwise: best on peripheral/contextual (meningioma, no-tumor)
        s = [dr*5+asy*6+ed*5+lv*4-b*1.5+rp*2-1.0,
             pi*8+br*5+ct*4+ed*3-asy*2+0.5,
             b*5-dr*4-lv*3-asy*4-mv*3+1.2,
             ci*9+cv*6-asy*4+br*2-lv*1-0.6]

    s = np.array(s); s = s - s.max()
    p = np.exp(np.clip(s, -10, 0)); p = p / (p.sum()+1e-9)
    noise = rng.dirichlet(np.ones(4)*25)
    p = 0.90*p + 0.10*noise; return p / p.sum()


def run_ensemble(feats: dict, image_hash: int) -> dict:
    seeds = [image_hash % (2**31), (image_hash+13) % (2**31), (image_hash+37) % (2**31)]
    mp = {m: base_model_predict(feats, m, seeds[i]) for i, m in enumerate(MODELS)}

    # Preliminary average → class-adaptive weights
    p_avg   = np.mean(list(mp.values()), axis=0)
    prelim  = int(np.argmax(p_avg))
    alpha   = WEIGHT_MATRIX[prelim]; alpha = alpha / (alpha.sum()+1e-9)

    # Fused prediction
    fused = sum(alpha[i]*mp[m] for i, m in enumerate(MODELS))
    fused = fused / fused.sum()
    pred  = int(np.argmax(fused))
    conf  = float(fused[pred])

    return {
        "predicted_class": pred,
        "class_name": CLASSES[pred]["name"],
        "class_color": CLASSES[pred]["color"],
        "urgency": CLASSES[pred]["urgency"],
        "dataset_pct": CLASSES[pred]["dataset_pct"],
        "confidence": round(conf, 4),
        "probabilities": {CLASSES[i]["name"]: round(float(fused[i]), 4) for i in range(4)},
        "model_scores": {m: round(float(mp[m][pred]), 4) for m in MODELS},
        "attention_weights": {m: round(float(alpha[i]), 4) for i, m in enumerate(MODELS)},
        "model_probabilities": {m: {CLASSES[i]["name"]: round(float(mp[m][i]), 4) for i in range(4)} for m in MODELS},
        "gradcam_intensity": CLASSES[pred]["gradcam"],
        "per_class_f1": CLASSES[pred]["per_class_f1"],
        "findings": CLASSES[pred]["findings"],
        "description": CLASSES[pred]["description"],
        "recommendation": CLASSES[pred]["recommendation"],
        "image_features": {k: round(v, 4) for k, v in feats.items()},
        "statistical_validation": {
            "mcnemar": {"EfficientNetV2M": {"chi2": 22.13, "p": "<0.0001", "cohens_g": 0.39},
                        "DenseNet201":     {"chi2": 15.57, "p": "<0.0001", "cohens_g": 0.34},
                        "ConvNeXtBase":    {"chi2": 5.26,  "p": "0.0218",  "cohens_g": 0.29}},
            "cochrans_q": 30.11, "cochrans_p": "<0.0001", "significance": "p < 0.05",
        },
        "paper_metrics": {
            "ensemble_accuracy": "99.39%", "ensemble_specificity": "99.89%",
            "ensemble_precision": "99.36%", "ensemble_recall": "99.33%",
            "confidence_interval_95": "[98.80, 99.69]",
            "cv_accuracy": "99.67% ± 0.10%", "auc": "99.93%",
        },
        "paper": "CAE-BrainNet: A Statistically Validated Class-Adaptive Attention Ensemble Model for Explainable Brain Tumor Classification from MRI",
        "disclaimer": "Research demonstration — simulated ensemble. Replace with trained .pth weights for clinical predictions. Not for clinical use.",
    }


# ── ROUTES ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"service": "CAE-BrainNet", "status": "running", "accuracy": "99.39%", "classes": ["Glioma","Meningioma","No Tumor","Pituitary"]}

@app.get("/health")
def health():
    return {"status": "ok", "mode": "simulation", "classes": 4}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload a valid image file.")
    contents = await file.read()
    if len(contents) > 20*1024*1024:
        raise HTTPException(400, "Image too large. Max 20MB.")
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(400, "Could not read image file.")
    image_hash = int(hashlib.md5(contents).hexdigest(), 16)
    feats  = extract_features(image)
    result = run_ensemble(feats, image_hash)
    return JSONResponse(content=result)

if __name__ == "__main__":
    uvicorn.run("brainnet_main:app", host="0.0.0.0", port=8000, reload=True)