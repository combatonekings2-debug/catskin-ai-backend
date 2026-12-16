"""
CatSkin AI - Pelatihan Lokal MobileNetV2 v4_extended (2-Tahap Diperpanjang)
Menjalankan arsitektur & konfigurasi CatSkin_AI_Training_v4_Colab.ipynb secara lokal
(Split 80/10/10 Train/Val/Test, Tahap 1 = 15 epoch, Tahap 2 = 30 epoch top-45 non-BN layers,
evaluasi Test Set Single-Pass & TTA 5x, perbandingan v2 vs v3 vs v4, serta ekspor grafik PNG).

CATATAN: Tidak menyentuh/menghapus model_kulit_kucing_v2_final.keras maupun model_kulit_kucing_v3_retrained.keras.
"""

import os
import sys
import json
import time
from datetime import datetime
import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageDraw, ImageFont

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BACKEND_DIR)
sys.path.insert(0, BACKEND_DIR)

import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

CLASS_NAMES = ["Dermatitis", "Flea_Allergy", "Healthy", "Ringworm", "Scabies"]
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
STAGE1_EPOCHS = 15
STAGE2_EPOCHS = 30
UNFREEZE_TOP_LAYERS = 45

DATASET_DIR = os.path.join(BACKEND_DIR, "dataset")
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
V4_MODEL_PATH = os.path.join(MODELS_DIR, "model_kulit_kucing_v4_extended.keras")
V4_STAGE2_TMP = os.path.join(MODELS_DIR, ".tmp_v4_stage2.keras")
V4_INFO_PATH = os.path.join(MODELS_DIR, "model_kulit_kucing_v4_extended_info.json")
CURVE_PNG_PATH = os.path.join(MODELS_DIR, "kurva_training_v4.png")
CM_PNG_PATH = os.path.join(MODELS_DIR, "confusion_matrix_v4.png")
V2_MODEL_PATH = os.path.join(MODELS_DIR, "model_kulit_kucing_v2_final.keras")
V3_MODEL_PATH = os.path.join(MODELS_DIR, "model_kulit_kucing_v3_retrained.keras")


def load_padded_dataset():
    images, labels = [], []
    counts = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(DATASET_DIR, cls_name)
        if not os.path.isdir(cls_dir):
            raise RuntimeError(f"Folder kelas tidak ditemukan: {cls_dir}")
        files = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith(VALID_EXTS))
        ok = 0
        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            try:
                with Image.open(fpath) as im:
                    im = ImageOps.exif_transpose(im)
                    if im.mode != "RGB":
                        im = im.convert("RGB")
                    padded = ImageOps.pad(im, IMG_SIZE, color=(128, 128, 128))
                    images.append(np.array(padded, dtype=np.uint8))
                    labels.append(cls_idx)
                    ok += 1
            except Exception as exc:
                print(f"[WARN] Lewati file rusak {fpath}: {exc}")
        counts[cls_name] = ok
    return np.stack(images, axis=0), np.array(labels, dtype=np.int32), counts


def stratified_split_3way(X, y, val_ratio=0.10, test_ratio=0.10, seed=SEED):
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for cls_idx in range(len(CLASS_NAMES)):
        idx = np.where(y == cls_idx)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        n_test = max(1, int(round(len(idx) * test_ratio)))
        te_idx.extend(idx[:n_test].tolist())
        va_idx.extend(idx[n_test : n_test + n_val].tolist())
        tr_idx.extend(idx[n_test + n_val :].tolist())
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    rng.shuffle(te_idx)
    return (
        X[tr_idx], y[tr_idx],
        X[va_idx], y[va_idx],
        X[te_idx], y[te_idx],
    )


def compute_sample_weights(y_tr):
    total = float(len(y_tr))
    num_classes = float(len(CLASS_NAMES))
    counts = np.bincount(y_tr, minlength=len(CLASS_NAMES)).astype(np.float32)
    cw = {c: total / (num_classes * max(1.0, float(counts[c]))) for c in range(len(CLASS_NAMES))}
    cw[CLASS_NAMES.index("Ringworm")] *= 1.15
    cw[CLASS_NAMES.index("Dermatitis")] *= 1.10
    sw = np.array([cw[int(lbl)] for lbl in y_tr], dtype=np.float32)
    return cw, sw


def augment_train(image, label, weight):
    img = tf.cast(image, tf.float32)
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=40.0)
    img = tf.image.random_contrast(img, lower=0.82, upper=1.18)
    img = tf.image.random_saturation(img, lower=0.82, upper=1.18)

    if tf.random.uniform([], 0.0, 1.0) < 0.70:
        frac = tf.random.uniform([], 0.82, 0.98)
        crop_size = tf.cast(tf.round(224.0 * frac), tf.int32)
        img = tf.image.random_crop(img, size=[crop_size, crop_size, 3])
        img = tf.image.resize(img, IMG_SIZE, method="bilinear")

    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label, weight


def make_datasets(X_train, y_train, sw_train, X_val, y_val, X_test, y_test):
    y_train_oh = tf.one_hot(y_train, depth=len(CLASS_NAMES), dtype=tf.float32)
    y_val_oh = tf.one_hot(y_val, depth=len(CLASS_NAMES), dtype=tf.float32)
    y_test_oh = tf.one_hot(y_test, depth=len(CLASS_NAMES), dtype=tf.float32)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train_oh, sw_train))
        .shuffle(len(X_train), seed=SEED, reshuffle_each_iteration=True)
        .map(augment_train, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val_oh))
        .map(lambda im, lb: (tf.cast(im, tf.float32), lb), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((X_test, y_test_oh))
        .map(lambda im, lb: (tf.cast(im, tf.float32), lb), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds, test_ds


def build_model():
    inputs = tf.keras.Input(shape=(224, 224, 3), name="input_rgb_255")
    x = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1.0,
        name="mobilenetv2_preprocess_rescaling",
    )(inputs)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn1")(x)
    x = tf.keras.layers.Dropout(0.35, name="head_drop1")(x)
    x = tf.keras.layers.Dense(
        192,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="head_dense",
    )(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn2")(x)
    x = tf.keras.layers.Dropout(0.25, name="head_drop2")(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="catskin_mobilenetv2_v4_extended")
    return model, base_model


def load_keras_compat(model_path):
    import keras
    orig_init = keras.layers.Dense.__init__

    def patched_init(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        return orig_init(self, *args, **kwargs)

    keras.layers.Dense.__init__ = patched_init
    try:
        return tf.keras.models.load_model(model_path)
    finally:
        keras.layers.Dense.__init__ = orig_init


def compute_metrics(y_true, y_pred):
    n_cls = len(CLASS_NAMES)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    acc = float(np.mean(y_true == y_pred)) * 100.0
    report = {}
    f1s, supports = [], []
    for idx, c in enumerate(CLASS_NAMES):
        tp = float(cm[idx, idx])
        fp = float(np.sum(cm[:, idx]) - tp)
        fn = float(np.sum(cm[idx, :]) - tp)
        supp = int(np.sum(cm[idx, :]))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        report[c] = {"precision": prec, "recall": rec, "f1-score": f1, "support": float(supp)}
        f1s.append(f1)
        supports.append(supp)

    total_supp = max(1, sum(supports))
    macro_f1 = float(np.mean(f1s)) * 100.0
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_supp) * 100.0
    report["accuracy"] = acc / 100.0
    report["macro avg"] = {
        "precision": float(np.mean([report[c]["precision"] for c in CLASS_NAMES])),
        "recall": float(np.mean([report[c]["recall"] for c in CLASS_NAMES])),
        "f1-score": macro_f1 / 100.0,
        "support": float(total_supp),
    }
    report["weighted avg"] = {
        "precision": float(sum(report[c]["precision"] * report[c]["support"] for c in CLASS_NAMES) / total_supp),
        "recall": acc / 100.0,
        "f1-score": weighted_f1 / 100.0,
        "support": float(total_supp),
    }
    return {
        "accuracy": round(acc, 2),
        "macro_f1": round(macro_f1, 2),
        "weighted_f1": round(weighted_f1, 2),
        "report": report,
        "confusion_matrix": cm.tolist(),
    }


def predict_tta_on_array(keras_model, x_uint8, divide_255=False):
    weights = np.array([0.30, 0.20, 0.20, 0.15, 0.15], dtype=np.float64)
    all_probs = []
    for arr in x_uint8:
        im = Image.fromarray(arr)
        w, h = im.size
        dx, dy = max(1, int(round(w * 0.04))), max(1, int(round(h * 0.04)))
        zoom92 = ImageOps.pad(im.crop((dx, dy, w - dx, h - dy)), IMG_SIZE, color=(128, 128, 128))
        batch = np.stack(
            [
                arr.astype(np.float32),
                np.array(ImageOps.mirror(im), dtype=np.float32),
                np.array(zoom92, dtype=np.float32),
                np.array(ImageEnhance.Brightness(im).enhance(1.08), dtype=np.float32),
                np.array(ImageEnhance.Brightness(im).enhance(0.92), dtype=np.float32),
            ],
            axis=0,
        )
        if divide_255:
            batch = batch / 255.0
        preds = keras_model.predict(batch, verbose=0)
        avg = np.average(preds, axis=0, weights=weights)
        s = float(np.sum(avg))
        all_probs.append(avg / s if s > 0 else avg)
    return np.array(all_probs)


def _get_font(size=16):
    for name in ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


def render_training_curves_png(acc, val_acc, loss, val_loss, s1_len, out_path):
    """Render grafik kurva Training/Validation Accuracy & Loss resolusi tinggi memakai Pillow."""
    W, H = 1400, 560
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _get_font(20)
    f_label = _get_font(15)
    f_small = _get_font(13)

    n = max(1, len(acc))

    def draw_panel(x0, y0, pw, ph, title, series_a, series_b, label_a, label_b, y_min, y_max):
        draw.text((x0 + 20, y0 - 34), title, fill=(20, 30, 50), font=f_title)
        draw.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(160, 170, 185), width=2)
        for step in range(5):
            frac = step / 4.0
            yy = int(y0 + ph - frac * ph)
            val = y_min + frac * (y_max - y_min)
            draw.line([(x0, yy), (x0 + pw, yy)], fill=(232, 236, 242), width=1)
            draw.text((x0 - 48, yy - 8), f"{val:.2f}", fill=(80, 90, 105), font=f_small)

        if 0 < s1_len < n:
            sx = int(x0 + ((s1_len - 1) / max(1, n - 1)) * pw)
            for yy in range(y0, y0 + ph, 10):
                draw.line([(sx, yy), (sx, min(yy + 5, y0 + ph))], fill=(140, 140, 140), width=2)
            draw.text((sx + 6, y0 + 8), "Fine-Tune", fill=(100, 100, 100), font=f_small)

        def to_pts(vals):
            pts = []
            for idx, v in enumerate(vals):
                px = int(x0 + (idx / max(1, n - 1)) * pw)
                norm_y = (float(v) - y_min) / max(1e-6, (y_max - y_min))
                norm_y = max(0.0, min(1.0, norm_y))
                py = int(y0 + ph - norm_y * ph)
                pts.append((px, py))
            return pts

        pts_a = to_pts(series_a)
        pts_b = to_pts(series_b)
        if len(pts_a) >= 2:
            draw.line(pts_a, fill=(37, 99, 235), width=3)
            draw.line(pts_b, fill=(234, 88, 12), width=3)

        # Legend
        lx, ly = x0 + pw - 210, y0 + 16
        draw.rectangle([lx - 8, ly - 6, x0 + pw - 10, ly + 48], fill=(255, 255, 255), outline=(210, 215, 225))
        draw.line([(lx, ly + 8), (lx + 24, ly + 8)], fill=(37, 99, 235), width=3)
        draw.text((lx + 32, ly), label_a, fill=(30, 40, 60), font=f_small)
        draw.line([(lx, ly + 30), (lx + 24, ly + 30)], fill=(234, 88, 12), width=3)
        draw.text((lx + 32, ly + 22), label_b, fill=(30, 40, 60), font=f_small)

        draw.text((x0 + pw // 2 - 40, y0 + ph + 16), f"Epoch (1..{n})", fill=(60, 70, 85), font=f_label)

    draw_panel(80, 65, 580, 420, "Training & Validation Accuracy (v4)", acc, val_acc, "Train Accuracy", "Val Accuracy", 0.0, 1.0)
    max_loss = max(1.5, float(max(loss + val_loss)) * 1.05)
    draw_panel(760, 65, 580, 420, "Training & Validation Loss (v4)", loss, val_loss, "Train Loss", "Val Loss", 0.0, max_loss)
    img.save(out_path)


def render_confusion_matrix_png(cm, acc_pct, out_path):
    """Render heatmap Confusion Matrix 5x5 siap pakai Bab IV memakai Pillow."""
    W, H = 820, 760
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _get_font(22)
    f_label = _get_font(15)
    f_num = _get_font(24)

    draw.text((130, 24), f"Confusion Matrix Test Set — MobileNetV2 v4 (TTA: {acc_pct:.2f}%)", fill=(20, 30, 50), font=f_title)
    left, top, cell = 175, 95, 110
    max_val = max(1, max(max(row) for row in cm))

    for r in range(len(CLASS_NAMES)):
        draw.text((22, top + r * cell + 44), CLASS_NAMES[r], fill=(30, 41, 59), font=f_label)
        for c in range(len(CLASS_NAMES)):
            val = cm[r][c]
            intensity = val / max_val
            red = int(241 - intensity * 210)
            green = int(245 - intensity * 165)
            blue = int(252 - intensity * 72)
            x0, y0 = left + c * cell, top + r * cell
            draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=(red, green, blue), outline=(203, 213, 225), width=2)
            txt_color = (255, 255, 255) if intensity > 0.52 else (15, 23, 42)
            draw.text((x0 + 42, y0 + 38), str(val), fill=txt_color, font=f_num)

    for c in range(len(CLASS_NAMES)):
        draw.text((left + c * cell + 8, top + len(CLASS_NAMES) * cell + 16), CLASS_NAMES[c][:11], fill=(30, 41, 59), font=f_label)

    draw.text((left + 210, top + len(CLASS_NAMES) * cell + 52), "Predicted Label", fill=(51, 65, 85), font=f_label)
    img.save(out_path)


def print_metrics(title, m):
    print(f"\n=== {title} ===")
    print(f"Accuracy: {m['accuracy']:.2f}% | Macro F1: {m['macro_f1']:.2f}% | Weighted F1: {m['weighted_f1']:.2f}%")
    print(f"{'Kelas':<15} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>8}")
    print("-" * 58)
    for c in CLASS_NAMES:
        r = m["report"][c]
        print(f"{c:<15} {r['precision']*100:>9.2f}% {r['recall']*100:>9.2f}% {r['f1-score']*100:>9.2f}% {int(r['support']):>8}")


def test_user_photos(model_path_list):
    from app.cnn_service import CNNService
    cases = [
        ("Clean Eye Ringworm (.webp)", r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797437496543_89c94ca4.webp", None),
        ("Forehead Ringworm 1:1 Crop", r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797283148331_8a25b9b7.jpg", "center_square"),
        ("Above-Eye Lesion Full", r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797435308173_959f80c9.jpg", None),
    ]
    for tag, mpath in model_path_list:
        if not os.path.exists(mpath):
            continue
        svc = CNNService.__new__(CNNService)
        svc.model_path = mpath
        svc.class_names = list(CNNService.DEFAULT_CLASS_NAMES)
        svc.model = load_keras_compat(mpath)
        svc.mode = "REAL"
        print(f"\n--- Uji Foto Nyata TTA ({tag}) ---")
        for name, img_path, mode in cases:
            if not os.path.exists(img_path):
                continue
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if mode == "center_square":
                    w, h = im.size
                    side = min(w, h)
                    im = im.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
                res = svc.predict_with_tta(im)
            print(f"  * {name:<28} -> {res['class_name']} ({res['confidence']}%) | probs={res['probabilities']}")


def main():
    t0 = time.time()
    tf.keras.utils.set_random_seed(SEED)

    print("=" * 68)
    print("CATSKIN AI - PELATIHAN MOBILENETV2 v4_extended (80/10/10 | 15+30 EP)")
    print("=" * 68)

    X_all, y_all, counts = load_padded_dataset()
    X_train, y_train, X_val, y_val, X_test, y_test = stratified_split_3way(X_all, y_all)
    print(f"[1/6] Dataset: {len(X_all)} citra {counts}")
    print(f"      Split 80/10/10 -> Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    cw, sw_train = compute_sample_weights(y_train)
    print("      Class weights:", {CLASS_NAMES[k]: round(v, 3) for k, v in cw.items()})
    train_ds, val_ds, test_ds = make_datasets(X_train, y_train, sw_train, X_val, y_val, X_test, y_test)

    print("\n[2/6] Membangun model MobileNetV2 (internal Rescaling [-1, 1])...")
    model, base_model = build_model()

    print(f"\n[3/6] Tahap 1: Feature Extraction ({STAGE1_EPOCHS} epoch, backbone frozen)...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
        ],
        verbose=2,
    )
    s1_val_loss, s1_val_acc = model.evaluate(val_ds, verbose=0)
    print(f"-> Tahap 1 Best Val Accuracy: {s1_val_acc * 100:.2f}% | Val Loss: {s1_val_loss:.4f}")
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(V4_MODEL_PATH)

    print(f"\n[4/6] Tahap 2: Extended Fine-Tuning ({STAGE2_EPOCHS} epoch, top {UNFREEZE_TOP_LAYERS} non-BN layers)...")
    base_model.trainable = True
    fine_tune_from = max(0, len(base_model.layers) - UNFREEZE_TOP_LAYERS)
    for idx, layer in enumerate(base_model.layers):
        if idx < fine_tune_from or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    if os.path.exists(V4_STAGE2_TMP):
        os.remove(V4_STAGE2_TMP)

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(V4_STAGE2_TMP, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=7, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        ],
        verbose=2,
    )

    best_val_acc = s1_val_acc * 100.0
    if os.path.exists(V4_STAGE2_TMP):
        s2_model = load_keras_compat(V4_STAGE2_TMP)
        s2_val_loss, s2_val_acc = s2_model.evaluate(val_ds, verbose=0)
        print(f"-> Tahap 2 Best Val Accuracy: {s2_val_acc * 100:.2f}% | Val Loss: {s2_val_loss:.4f}")
        if s2_val_acc >= s1_val_acc:
            s2_model.save(V4_MODEL_PATH)
            best_val_acc = s2_val_acc * 100.0
            print("-> Memilih checkpoint Tahap 2 sebagai model terbaik.")
        else:
            print("-> Mempertahankan checkpoint Tahap 1.")
        os.remove(V4_STAGE2_TMP)

    print("\n[5/6] Evaluasi Final pada Held-Out Test Set (10% Unseen) & Perbandingan v2 vs v3 vs v4:")
    best_v4 = load_keras_compat(V4_MODEL_PATH)
    test_loss, test_acc_single = best_v4.evaluate(test_ds, verbose=0)
    v4_single_preds = np.argmax(best_v4.predict(test_ds, verbose=0), axis=1)
    v4_single_m = compute_metrics(y_test, v4_single_preds)

    v4_tta_probs = predict_tta_on_array(best_v4, X_test, divide_255=False)
    v4_tta_preds = np.argmax(v4_tta_probs, axis=1)
    v4_tta_m = compute_metrics(y_test, v4_tta_preds)

    print_metrics("v4_extended — Test Set (Single-Pass)", v4_single_m)
    print_metrics("v4_extended — Test Set (TTA 5x)", v4_tta_m)

    if os.path.exists(V3_MODEL_PATH):
        m_v3 = load_keras_compat(V3_MODEL_PATH)
        v3_tta_preds = np.argmax(predict_tta_on_array(m_v3, X_test, divide_255=False), axis=1)
        print_metrics("v3_retrained — Test Set yang sama (TTA 5x)", compute_metrics(y_test, v3_tta_preds))

    if os.path.exists(V2_MODEL_PATH):
        m_v2 = load_keras_compat(V2_MODEL_PATH)
        v2_tta_preds = np.argmax(predict_tta_on_array(m_v2, X_test, divide_255=True), axis=1)
        print_metrics("v2_final — Test Set yang sama (TTA 5x)", compute_metrics(y_test, v2_tta_preds))

    print("\n[6/6] Menyimpan metadata JSON dan grafik PNG Bab IV...")
    acc_hist = [float(v) for v in (h1.history["accuracy"] + h2.history["accuracy"])]
    val_acc_hist = [float(v) for v in (h1.history["val_accuracy"] + h2.history["val_accuracy"])]
    loss_hist = [float(v) for v in (h1.history["loss"] + h2.history["loss"])]
    val_loss_hist = [float(v) for v in (h1.history["val_loss"] + h2.history["val_loss"])]

    render_training_curves_png(acc_hist, val_acc_hist, loss_hist, val_loss_hist, len(h1.history["accuracy"]), CURVE_PNG_PATH)
    render_confusion_matrix_png(v4_tta_m["confusion_matrix"], v4_tta_m["accuracy"], CM_PNG_PATH)

    with open(V4_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "val_accuracy": round(best_val_acc, 2),
                "test_accuracy": v4_single_m["accuracy"],
                "test_accuracy_tta": v4_tta_m["accuracy"],
                "test_loss": round(float(test_loss), 4),
                "macro_f1": v4_tta_m["macro_f1"],
                "weighted_f1": v4_tta_m["weighted_f1"],
                "total_samples": int(len(X_all)),
                "train_samples": int(len(X_train)),
                "val_samples": int(len(X_val)),
                "test_samples": int(len(X_test)),
                "epochs_stage1_ran": int(len(h1.history["accuracy"])),
                "epochs_stage2_ran": int(len(h2.history["accuracy"])),
                "optimal_preprocessing": "Internal MobileNetV2 [-1, 1] + Letterbox Pad",
                "class_names": CLASS_NAMES,
                "report": v4_tta_m["report"],
                "confusion_matrix": v4_tta_m["confusion_matrix"],
                "created_at": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )

    test_user_photos([("v3_retrained", V3_MODEL_PATH), ("v4_extended", V4_MODEL_PATH)])
    print(f"\n[SELESAI] Total waktu: {(time.time() - t0) / 60:.1f} menit")
    print(f"Grafik tersimpan: {CURVE_PNG_PATH} & {CM_PNG_PATH}")


if __name__ == "__main__":
    main()
