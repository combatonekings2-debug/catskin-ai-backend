"""
CatSkin AI - Build Out-of-Distribution (OOD) Feature Bank for Cat Skin Validation
Mengekstrak embedding 1280-dim dari MobileNetV2 ImageNet (GlobalAveragePooling2D)
untuk seluruh citra dataset kulit kucing yang terkurasi, lalu menghitung statistik
Leave-One-Out (LOO) cosine similarity agar objek non-kucing (wajah manusia,
kertas/sampul buku, tangan, benda mati, kendaraan, dsb.) dapat ditolak secara akurat.
"""

import os
import sys
import time
import numpy as np
from PIL import Image, ImageOps

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BACKEND_DIR, "dataset")
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
OUTPUT_PATH = os.path.join(MODELS_DIR, "cat_skin_ood_bank.npz")

CLASS_NAMES = ["Dermatitis", "Flea_Allergy", "Healthy", "Ringworm", "Scabies"]
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")
IMG_SIZE = (224, 224)


def load_dataset_images():
    arrays = []
    labels = []
    paths = []

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(DATASET_DIR, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        files = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith(VALID_EXTS))
        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            try:
                with Image.open(fpath) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB").resize(IMG_SIZE)
                    arrays.append(np.array(im, dtype=np.float32))
                    labels.append(cls_idx)
                    paths.append(fpath)
            except Exception as exc:
                print(f"[WARN] Lewati {fpath}: {exc}")

    return arrays, np.array(labels, dtype=np.int32), paths


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def topk_mean(sim_matrix: np.ndarray, k: int = 5) -> np.ndarray:
    part = np.partition(sim_matrix, -k, axis=1)[:, -k:]
    return np.mean(part, axis=1)


def main():
    t0 = time.time()
    import tensorflow as tf

    print("=" * 65)
    print("CATSKIN AI - BUILD CAT SKIN OOD EMBEDDING BANK")
    print("=" * 65)

    arrays, labels, paths = load_dataset_images()
    total = len(arrays)
    print(f"[1/4] Total gambar dataset termuat: {total}")
    if total < 50:
        raise RuntimeError(f"Dataset terlalu kecil ({total} gambar).")

    print("[2/4] Memuat ImageNet MobileNetV2 & mengekstrak embedding 1280-dim...")
    base = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=True)
    feat_model = tf.keras.Model(inputs=base.input, outputs=[base.layers[-2].output, base.output])

    X = tf.keras.applications.mobilenet_v2.preprocess_input(np.stack(arrays, axis=0))
    feats_list = []
    batch_size = 32
    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        f_batch, _ = feat_model.predict(X[start:end], verbose=0)
        feats_list.append(f_batch)
        if end % 256 == 0 or end == total:
            print(f"      Progres: {end}/{total}")

    embeddings = l2_normalize(np.concatenate(feats_list, axis=0).astype(np.float32))

    print("[3/4] Menghitung Leave-One-Out (LOO) Top-5 Cosine Similarity...")
    sim_matrix = embeddings @ embeddings.T
    np.fill_diagonal(sim_matrix, -1.0)
    loo_scores = topk_mean(sim_matrix, k=5)

    loo_min = float(np.min(loo_scores))
    loo_p01 = float(np.percentile(loo_scores, 1))
    loo_p02 = float(np.percentile(loo_scores, 2))
    loo_p03 = float(np.percentile(loo_scores, 3))
    loo_p05 = float(np.percentile(loo_scores, 5))
    loo_p10 = float(np.percentile(loo_scores, 10))
    loo_med = float(np.median(loo_scores))

    recommended_threshold = max(0.56, min(0.585, round(loo_p02 - 0.01, 3)))

    print(f"      LOO min={loo_min:.3f} p01={loo_p01:.3f} p02={loo_p02:.3f} p03={loo_p03:.3f} p05={loo_p05:.3f} p10={loo_p10:.3f} med={loo_med:.3f}")
    print(f"      Rekomendasi threshold OOD: {recommended_threshold:.3f}")
    print(f"      LOO >= threshold: {np.mean(loo_scores >= recommended_threshold) * 100:.2f}%")

    print("[4/4] Menguji sampel non-kucing vs foto kucing nyata...")
    samples = [
        ("NON-CAT: Face closeup", os.path.join(DATASET_DIR, "uploads", "68cd7043-504f-4d4b-904f-4326ad0bc00b.jpg")),
        ("NON-CAT: Face portrait", os.path.join(DATASET_DIR, "uploads", "4e8ace1a-ccdf-4289-ba2d-3a9b6dcc8ffb.jpg")),
        ("NON-CAT: Yellow cover", os.path.join(DATASET_DIR, "uploads", "8119ec8f-da5f-4b84-b6de-90bed46a96be.jpg")),
        ("REAL CAT: Flea upload", os.path.join(DATASET_DIR, "uploads", "62a64da8-253a-4a31-b0ea-ee8b4f5ef9fc.jpg")),
        (
            "REAL CAT: Ringworm cam",
            r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797654018428_2b2633aa.jpg",
        ),
        (
            "REAL CAT: Ringworm webp",
            r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797437496543_89c94ca4.webp",
        ),
    ]
    for label, spath in samples:
        if not os.path.exists(spath):
            print(f"      [SKIP] {label} tidak ditemukan")
            continue
        with Image.open(spath) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").resize(IMG_SIZE)
            sx = tf.keras.applications.mobilenet_v2.preprocess_input(
                np.expand_dims(np.array(im, dtype=np.float32), axis=0)
            )
        sf, sp = feat_model.predict(sx, verbose=0)
        sf = l2_normalize(sf.astype(np.float32))
        ss = (sf @ embeddings.T)[0]
        top5 = float(np.mean(np.sort(ss)[-5:]))
        feline = float(np.sum(sp[0][281:291])) * 100.0
        primate = float(np.sum(sp[0][365:385])) * 100.0
        status = "PASS" if top5 >= recommended_threshold else "REJECT"
        print(f"      {label:24s} | top5_cos={top5:.3f} | feline={feline:5.1f}% | primate={primate:5.1f}% | -> {status}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        embeddings=embeddings.astype(np.float16),
        labels=labels,
        class_names=np.array(CLASS_NAMES),
        loo_p01=np.float32(loo_p01),
        loo_p02=np.float32(loo_p02),
        loo_p03=np.float32(loo_p03),
        loo_p05=np.float32(loo_p05),
        recommended_threshold=np.float32(recommended_threshold),
    )
    size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
    print(f"\n[SELESAI] Tersimpan: {OUTPUT_PATH} ({size_mb:.2f} MB) dalam {time.time() - t0:.1f} detik.")


if __name__ == "__main__":
    main()
