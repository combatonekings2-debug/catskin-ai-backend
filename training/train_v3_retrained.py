"""
CatSkin AI - Retraining MobileNetV2 (v3_retrained)
Melatih ulang model MobileNetV2 secara lokal menggunakan dataset terkurasi di backend/dataset
dengan preprocessing identik ke produksi (ImageOps.pad + RGB), augmentasi pencahayaan/kontras,
internal Rescaling [-1, 1], label smoothing, dan fine-tuning 2 tahap.

CATATAN: Tidak menyentuh/menghapus model_kulit_kucing_v2_final.keras maupun NAHAWAND.ipynb.
"""

import os
import sys
import json
import time
from datetime import datetime
import numpy as np
from PIL import Image, ImageOps

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BACKEND_DIR)
sys.path.insert(0, BACKEND_DIR)

import tensorflow as tf

# Optimasi thread CPU agar stabil di Intel Core i3 (2 core / 4 thread)
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

CLASS_NAMES = ["Dermatitis", "Flea_Allergy", "Healthy", "Ringworm", "Scabies"]
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

DATASET_DIR = os.path.join(BACKEND_DIR, "dataset")
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
V3_MODEL_PATH = os.path.join(MODELS_DIR, "model_kulit_kucing_v3_retrained.keras")
V3_STAGE2_TMP = os.path.join(MODELS_DIR, ".tmp_v3_stage2.keras")
V3_INFO_PATH = os.path.join(MODELS_DIR, "model_kulit_kucing_v3_retrained_info.json")
V2_MODEL_PATH = os.path.join(MODELS_DIR, "model_kulit_kucing_v2_final.keras")


def load_padded_dataset():
    """Muat semua citra dataset dengan EXIF transpose & letterbox pad identik produksi."""
    images = []
    labels = []
    per_class_counts = {}

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(DATASET_DIR, cls_name)
        if not os.path.isdir(cls_dir):
            raise RuntimeError(f"Folder kelas tidak ditemukan: {cls_dir}")

        files = sorted(
            f for f in os.listdir(cls_dir) if f.lower().endswith(VALID_EXTS)
        )
        loaded_count = 0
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
                    loaded_count += 1
            except Exception as exc:
                print(f"[WARN] Lewati file rusak {fpath}: {exc}")
        per_class_counts[cls_name] = loaded_count

    X = np.stack(images, axis=0)
    y = np.array(labels, dtype=np.int32)
    return X, y, per_class_counts


def stratified_split(X, y, val_ratio=0.20, seed=SEED):
    """Split train/val terstratifikasi deterministik berbasis NumPy."""
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []

    for cls_idx in range(len(CLASS_NAMES)):
        cls_indices = np.where(y == cls_idx)[0]
        rng.shuffle(cls_indices)
        n_val = max(1, int(round(len(cls_indices) * val_ratio)))
        val_idx.extend(cls_indices[:n_val].tolist())
        train_idx.extend(cls_indices[n_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return (
        X[train_idx],
        y[train_idx],
        X[val_idx],
        y[val_idx],
    )


def compute_sample_weights(y_train):
    """Hitung bobot sampel seimbang dengan sedikit dorongan ke Ringworm & Dermatitis."""
    total = float(len(y_train))
    num_classes = float(len(CLASS_NAMES))
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(np.float32)

    class_weights = {}
    for c_idx in range(len(CLASS_NAMES)):
        w = total / (num_classes * max(1.0, float(counts[c_idx])))
        class_weights[c_idx] = w

    # Boost ringan pada kelas yang secara historis paling sering tertukar
    class_weights[CLASS_NAMES.index("Ringworm")] *= 1.15
    class_weights[CLASS_NAMES.index("Dermatitis")] *= 1.10

    sample_weights = np.array(
        [class_weights[int(label)] for label in y_train], dtype=np.float32
    )
    return class_weights, sample_weights


def augment_fn(image, label, weight):
    """Augmentasi pencahayaan, kontras, saturasi, flip, dan zoom acak pada training."""
    img = tf.cast(image, tf.float32)
    img = tf.image.random_flip_left_right(img, seed=SEED)
    img = tf.image.random_brightness(img, max_delta=40.0)
    img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
    img = tf.image.random_saturation(img, lower=0.85, upper=1.15)

    # Random crop & resize back (zoom 84%..100%) pada ~65% sampel
    do_zoom = tf.random.uniform([], 0.0, 1.0) < 0.65
    if do_zoom:
        frac = tf.random.uniform([], 0.84, 0.98)
        crop_size = tf.cast(tf.round(224.0 * frac), tf.int32)
        img = tf.image.random_crop(img, size=[crop_size, crop_size, 3])
        img = tf.image.resize(img, IMG_SIZE, method="bilinear")

    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label, weight


def make_datasets(X_train, y_train, sw_train, X_val, y_val):
    y_train_oh = tf.one_hot(y_train, depth=len(CLASS_NAMES), dtype=tf.float32)
    y_val_oh = tf.one_hot(y_val, depth=len(CLASS_NAMES), dtype=tf.float32)

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train_oh, sw_train))
    train_ds = (
        train_ds.shuffle(len(X_train), seed=SEED, reshuffle_each_iteration=True)
        .map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val_oh))
    val_ds = (
        val_ds.map(
            lambda img, lbl: (tf.cast(img, tf.float32), lbl),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds


def build_model():
    """Bangun MobileNetV2 dengan layer Rescaling [-1, 1] bawaan agar kompatibel dengan CNNService."""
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
    outputs = tf.keras.layers.Dense(
        len(CLASS_NAMES), activation="softmax", name="predictions"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="catskin_mobilenetv2_v3")
    return model, base_model


def compute_metrics(y_true, y_pred):
    """Hitung akurasi, precision, recall, F1 per kelas, macro/weighted F1, dan confusion matrix."""
    n_cls = len(CLASS_NAMES)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    acc = float(np.mean(y_true == y_pred)) * 100.0
    report = {}
    f1s = []
    supports = []

    for idx, cls_name in enumerate(CLASS_NAMES):
        tp = float(cm[idx, idx])
        fp = float(np.sum(cm[:, idx]) - tp)
        fn = float(np.sum(cm[idx, :]) - tp)
        support = int(np.sum(cm[idx, :]))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        report[cls_name] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": float(support),
        }
        f1s.append(f1)
        supports.append(support)

    total_supp = max(1, sum(supports))
    macro_f1 = float(np.mean(f1s)) * 100.0
    weighted_f1 = (
        float(sum(f * s for f, s in zip(f1s, supports)) / total_supp) * 100.0
    )

    report["accuracy"] = acc / 100.0
    report["macro avg"] = {
        "precision": float(np.mean([report[c]["precision"] for c in CLASS_NAMES])),
        "recall": float(np.mean([report[c]["recall"] for c in CLASS_NAMES])),
        "f1-score": macro_f1 / 100.0,
        "support": float(total_supp),
    }
    report["weighted avg"] = {
        "precision": float(
            sum(report[c]["precision"] * report[c]["support"] for c in CLASS_NAMES)
            / total_supp
        ),
        "recall": acc / 100.0,
        "f1-score": weighted_f1 / 100.0,
        "support": float(total_supp),
    }

    return {
        "val_accuracy": round(acc, 2),
        "macro_f1": round(macro_f1, 2),
        "weighted_f1": round(weighted_f1, 2),
        "report": report,
        "confusion_matrix": cm.tolist(),
    }


def load_keras_compat(model_path):
    """Load model dengan patch quantization_config seperti backend produksi."""
    import keras

    orig_dense_init = keras.layers.Dense.__init__

    def patched_dense_init(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        return orig_dense_init(self, *args, **kwargs)

    keras.layers.Dense.__init__ = patched_dense_init
    try:
        return tf.keras.models.load_model(model_path)
    finally:
        keras.layers.Dense.__init__ = orig_dense_init


def print_metrics_summary(title, metrics):
    print(f"\n=== {title} ===")
    print(
        f"Val Accuracy: {metrics['val_accuracy']:.2f}% | "
        f"Macro F1: {metrics['macro_f1']:.2f}% | "
        f"Weighted F1: {metrics['weighted_f1']:.2f}%"
    )
    print(f"{'Kelas':<15} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>8}")
    print("-" * 58)
    for c in CLASS_NAMES:
        r = metrics["report"][c]
        print(
            f"{c:<15} {r['precision']*100:>9.2f}% {r['recall']*100:>9.2f}% "
            f"{r['f1-score']*100:>9.2f}% {int(r['support']):>8}"
        )


def test_user_cases(v3_path):
    """Uji foto nyata yang dilaporkan user menggunakan CNNService.predict_with_tta."""
    from app.cnn_service import CNNService

    cases = [
        (
            "Clean Eye Ringworm (.webp)",
            r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797437496543_89c94ca4.webp",
            None,
        ),
        (
            "Forehead Ringworm 1:1 Crop",
            r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797283148331_8a25b9b7.jpg",
            "center_square",
        ),
        (
            "Above-Eye Lesion Full",
            r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797435308173_959f80c9.jpg",
            None,
        ),
        (
            "Above-Eye Lesion Close-up",
            r"C:\Users\Naha Nidz\.gemini\antigravity\brain\13ac8ae2-9127-4f18-80ef-e45036ed836b\.user_uploaded\media_1797435308173_959f80c9.jpg",
            "eye_lesion_crop",
        ),
    ]

    for tag, mpath in [("v2_final", V2_MODEL_PATH), ("v3_retrained", v3_path)]:
        if not os.path.exists(mpath):
            continue
        svc = CNNService.__new__(CNNService)
        svc.model_path = mpath
        svc.class_names = list(CNNService.DEFAULT_CLASS_NAMES)
        svc.model = load_keras_compat(mpath)
        svc.mode = "REAL"
        print(f"\n--- Uji TTA Foto Nyata ({tag}) | internal_preprocess={svc._has_internal_preprocess()} ---")
        for name, img_path, mode in cases:
            if not os.path.exists(img_path):
                continue
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if mode == "center_square":
                    w, h = im.size
                    side = min(w, h)
                    im = im.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
                elif mode == "eye_lesion_crop":
                    w, h = im.size
                    im = im.crop((int(w * 0.33), int(h * 0.18), int(w * 0.67), int(h * 0.62)))
                res = svc.predict_with_tta(im)
            print(f"  * {name:<28} -> {res['class_name']} ({res['confidence']}%) | probs={res['probabilities']}")


def main():
    t_start = time.time()
    tf.keras.utils.set_random_seed(SEED)

    print("=" * 65)
    print("CATSKIN AI - RETRAINING MOBILENETV2 (v3_retrained)")
    print("=" * 65)

    print("\n[1/5] Memuat dataset dari:", DATASET_DIR)
    X, y, counts = load_padded_dataset()
    print(f"Total gambar termuat: {len(X)} | Per kelas: {counts}")

    X_train, y_train, X_val, y_val = stratified_split(X, y, val_ratio=0.20, seed=SEED)
    print(f"Split 80/20 -> Train: {len(X_train)} | Val (Held-out): {len(X_val)}")

    class_weights, sw_train = compute_sample_weights(y_train)
    print("Bobot kelas (weighted):", {CLASS_NAMES[k]: round(v, 3) for k, v in class_weights.items()})

    train_ds, val_ds = make_datasets(X_train, y_train, sw_train, X_val, y_val)

    print("\n[2/5] Membangun model MobileNetV2 (internal Rescaling [-1, 1])...")
    model, base_model = build_model()

    # Stage 1: Feature Extraction Warmup
    print("\n[3/5] Stage 1: Melatih head klasifikasi (backbone frozen)...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    callbacks_s1 = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=callbacks_s1,
        verbose=2,
    )

    # Simpan best Stage 1 ke disk sebagai jaring pengaman
    s1_preds = np.argmax(model.predict(val_ds, verbose=0), axis=1)
    s1_metrics = compute_metrics(y_val, s1_preds)
    print(f"\n-> Stage 1 Best Val Accuracy: {s1_metrics['val_accuracy']:.2f}% (Macro F1: {s1_metrics['macro_f1']:.2f}%)")
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(V3_MODEL_PATH)

    # Stage 2: Fine-Tuning 35 layer teratas backbone (semua BN tetap frozen)
    print("\n[4/5] Stage 2: Fine-tuning 35 layer teratas MobileNetV2 (BatchNorm frozen)...")
    base_model.trainable = True
    fine_tune_from = max(0, len(base_model.layers) - 35)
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
    if os.path.exists(V3_STAGE2_TMP):
        os.remove(V3_STAGE2_TMP)

    callbacks_s2 = [
        tf.keras.callbacks.ModelCheckpoint(
            V3_STAGE2_TMP,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=12,
        callbacks=callbacks_s2,
        verbose=2,
    )

    if os.path.exists(V3_STAGE2_TMP):
        s2_model = load_keras_compat(V3_STAGE2_TMP)
        s2_preds = np.argmax(s2_model.predict(val_ds, verbose=0), axis=1)
        s2_metrics = compute_metrics(y_val, s2_preds)
        print(f"\n-> Stage 2 Best Val Accuracy: {s2_metrics['val_accuracy']:.2f}% (Macro F1: {s2_metrics['macro_f1']:.2f}%)")
        if (s2_metrics["val_accuracy"], s2_metrics["macro_f1"]) > (
            s1_metrics["val_accuracy"],
            s1_metrics["macro_f1"],
        ):
            s2_model.save(V3_MODEL_PATH)
            print("-> Memilih checkpoint Stage 2 sebagai model terbaik.")
        else:
            print("-> Mempertahankan checkpoint Stage 1 (lebih unggul/setara).")
        os.remove(V3_STAGE2_TMP)

    # Evaluasi akhir v3 vs v2 pada validation split held-out yang SAMA
    print("\n[5/5] Evaluasi Final & Perbandingan Head-to-Head (Held-out Validation 20%):")
    best_v3 = load_keras_compat(V3_MODEL_PATH)
    v3_preds = np.argmax(best_v3.predict(val_ds, verbose=0), axis=1)
    v3_metrics = compute_metrics(y_val, v3_preds)

    with open(V3_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "val_accuracy": v3_metrics["val_accuracy"],
                "macro_f1": v3_metrics["macro_f1"],
                "weighted_f1": v3_metrics["weighted_f1"],
                "total_samples": int(len(X)),
                "train_samples": int(len(X_train)),
                "val_samples": int(len(X_val)),
                "optimal_preprocessing": "Internal MobileNetV2 [-1, 1] + Letterbox Pad",
                "class_names": CLASS_NAMES,
                "report": v3_metrics["report"],
                "confusion_matrix": v3_metrics["confusion_matrix"],
                "created_at": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )

    print_metrics_summary("MODEL BARU: v3_retrained (Held-out 20% Val)", v3_metrics)
    print("Confusion Matrix v3_retrained:", v3_metrics["confusion_matrix"])

    if os.path.exists(V2_MODEL_PATH):
        v2_model = load_keras_compat(V2_MODEL_PATH)
        X_val_01 = X_val.astype(np.float32) / 255.0
        v2_preds = np.argmax(v2_model.predict(X_val_01, batch_size=BATCH_SIZE, verbose=0), axis=1)
        v2_metrics = compute_metrics(y_val, v2_preds)
        print_metrics_summary("MODEL LAMA: v2_final (Held-out 20% Val yang sama)", v2_metrics)

    test_user_cases(V3_MODEL_PATH)
    elapsed = time.time() - t_start
    print(f"\n[SELESAI] Total waktu pelatihan & evaluasi: {elapsed/60:.1f} menit")


if __name__ == "__main__":
    main()
