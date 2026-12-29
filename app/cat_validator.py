"""
CatSkin AI - Cat Skin Image Validator & Out-of-Distribution (OOD) Detector
Memastikan bahwa gambar yang masuk ke sistem CNN benar-benar merupakan kulit/tubuh kucing
dan menolak objek lain (wajah manusia, tangan, kertas/buku, truk, jalanan, perabotan, benda mati, dsb.)
"""

import numpy as np
from PIL import Image
import math
import os
import json


class CatSkinValidator:
    """
    Validator multi-tahap:
    1. Multi-output ImageNet MobileNetV2 (1280-dim embedding + 1000-class detector):
       - OOD cosine similarity terhadap cat_skin_ood_bank.npz (1.171 citra kulit kucing)
       - Penolakan tegas anjing, primata/wajah manusia, dan objek non-hewan kuat
    2. Analisis Spektrum Warna Biologis Kulit & Bulu Mamalia (YCbCr + RGB space)
    3. Analisis Rasio Kegelapan / Kecerahan Ekstrem
    4. Analisis Entropi, Ketajaman (Laplacian variance) & Distribusi Probabilitas Softmax
    """

    MIN_ORGANIC_RATIO = 40.0
    MAX_EXTREME_DARK = 75.0
    MAX_EXTREME_BRIGHT = 50.0
    MAX_ARTIFICIAL_COLD = 35.0
    MIN_TEXTURE_VARIATION = 8.0
    MIN_MODEL_CONFIDENCE = 25.0
    BLUR_WARNING_THRESHOLD = 45.0
    LOW_MARGIN_THRESHOLD = 15.0
    HIGH_ENTROPY_THRESHOLD = 1.25
    LOW_CONFIDENCE_THRESHOLD = 50.0
    DEFAULT_OOD_THRESHOLD = 0.572

    _imagenet_model = None
    _class_idx = None
    _ood_bank = None
    _ood_threshold = DEFAULT_OOD_THRESHOLD

    @classmethod
    def _get_imagenet_model(cls):
        """Lazy load multi-output ImageNet MobileNetV2 (embedding GAP 1280-d + 1000 kelas)."""
        if cls._imagenet_model is None:
            try:
                import tensorflow as tf
                base = tf.keras.applications.MobileNetV2(
                    weights="imagenet", include_top=True
                )
                cls._imagenet_model = tf.keras.Model(
                    inputs=base.input,
                    outputs=[base.layers[-2].output, base.output],
                )
                idx_path = tf.keras.utils.get_file(
                    "imagenet_class_index.json",
                    "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json",
                    cache_subdir="models",
                )
                with open(idx_path, "r", encoding="utf-8") as f:
                    cls._class_idx = json.load(f)
                print("[OK] ImageNet Multi-Output OOD Detector loaded for non-cat rejection.")
            except Exception as e:
                print(f"[WARN] Gagal memuat ImageNet detector: {e}")
                cls._imagenet_model = False
        return cls._imagenet_model

    @classmethod
    def _get_ood_bank(cls):
        """Lazy load bank embedding L2-normalized dari models/cat_skin_ood_bank.npz."""
        if cls._ood_bank is None:
            backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            bank_path = os.path.join(backend_dir, "models", "cat_skin_ood_bank.npz")
            if os.path.exists(bank_path):
                try:
                    data = np.load(bank_path)
                    emb = data["embeddings"].astype(np.float32)
                    norms = np.linalg.norm(emb, axis=1, keepdims=True)
                    cls._ood_bank = emb / np.maximum(norms, 1e-8)
                    if "recommended_threshold" in data:
                        cls._ood_threshold = float(data["recommended_threshold"])
                    else:
                        cls._ood_threshold = cls.DEFAULT_OOD_THRESHOLD
                    print(
                        f"[OK] Cat Skin OOD Bank loaded: {cls._ood_bank.shape[0]} refs "
                        f"(threshold={cls._ood_threshold:.3f})."
                    )
                except Exception as e:
                    print(f"[WARN] Gagal memuat cat_skin_ood_bank.npz: {e}")
                    cls._ood_bank = False
            else:
                print(f"[WARN] Bank OOD tidak ditemukan di: {bank_path}")
                cls._ood_bank = False
        return cls._ood_bank

    @classmethod
    def detect_general_object(cls, image: Image.Image) -> dict:
        """
        Mendeteksi apakah citra benar-benar area kulit/bulu kucing menggunakan:
        - OOD top-5 cosine similarity terhadap 1.171 citra kulit kucing (primary gate)
        - Deteksi khusus anjing/primata/objek non-hewan dari 1.000 kategori ImageNet
        """
        model = cls._get_imagenet_model()
        ood_bank = cls._get_ood_bank()

        if not model or model is False or not cls._class_idx:
            return {
                "is_animal": True,
                "animal_score": 50.0,
                "feline_score": 0.0,
                "dog_score": 0.0,
                "primate_score": 0.0,
                "top1_label": "unknown",
                "top1_prob": 0.0,
                "top_predictions": [],
                "ood_similarity": None,
                "ood_threshold": round(cls._ood_threshold, 3),
                "rejection_reason": None,
            }

        try:
            import tensorflow as tf
            img = image.convert("RGB").resize((224, 224))
            x = tf.keras.applications.mobilenet_v2.preprocess_input(
                np.expand_dims(np.array(img, dtype="float32"), 0)
            )
            emb_raw, preds_raw = model.predict(x, verbose=0)
            preds = preds_raw[0]
            emb = emb_raw[0].astype(np.float32)
            emb = emb / max(float(np.linalg.norm(emb)), 1e-8)

            top5_idx = np.argsort(preds)[-5:][::-1]
            top_labels = [cls._class_idx[str(i)][1] for i in top5_idx]
            top_scores = [float(preds[i]) for i in top5_idx]

            top1_idx = int(top5_idx[0])
            top1_prob = top_scores[0] * 100.0
            top1_clean = top_labels[0].replace("_", " ")

            # Skor kelompok kelas ImageNet
            # 0-397: Animalia | 151-268: Anjing | 281-290: Kucing/Felidae | 365-384: Primata
            feline_score = float(np.sum(preds[281:291])) * 100.0
            dog_score = float(np.sum(preds[151:269])) * 100.0
            primate_score = float(np.sum(preds[365:385])) * 100.0
            total_animal_score = float(np.sum(preds[:398])) * 100.0

            ood_similarity = None
            has_ood_bank = (ood_bank is not False) and (ood_bank is not None)
            if has_ood_bank:
                sims = ood_bank @ emb
                top_k = min(5, sims.shape[0])
                ood_similarity = float(np.mean(np.sort(sims)[-top_k:]))

            is_valid_subject = True
            rejection_reason = None
            thr = cls._ood_threshold

            # a) Penolakan tegas anjing / primata (wajah manusia sering memicu skor primata)
            if (
                dog_score >= 35.0
                and feline_score < 5.0
                and (ood_similarity is None or ood_similarity < thr + 0.06)
            ):
                is_valid_subject = False
                rejection_reason = (
                    f"Sistem mendeteksi objek menyerupai anjing ('{top1_clean}', skor anjing {dog_score:.1f}%), "
                    "bukan kulit kucing."
                )
            elif primate_score >= 15.0 and feline_score < 5.0:
                is_valid_subject = False
                rejection_reason = (
                    f"Sistem mendeteksi objek wajah/primata ('{top1_clean}'), bukan area kulit kucing."
                )

            # b) Gate utama OOD feature-space (menolak wajah manusia, kertas/buku, dinding, tangan, benda mati)
            if is_valid_subject and has_ood_bank and ood_similarity is not None:
                if ood_similarity < thr and feline_score < 15.0:
                    is_valid_subject = False
                    rejection_reason = (
                        f"Pola visual tidak cocok dengan citra kulit/bulu kucing "
                        f"(skor kemiripan {ood_similarity * 100:.1f}% < batas {thr * 100:.1f}%, "
                        f"objek terdekat: '{top1_clean}')."
                    )

            # c) Penolakan objek non-hewan kuat di top-1 (pakaian, alat musik, kendaraan, furnitur, buku, dsb.)
            if (
                is_valid_subject
                and top1_idx >= 398
                and top1_prob >= 22.0
                and feline_score < 5.0
                and (ood_similarity is None or ood_similarity < thr + 0.055)
            ):
                is_valid_subject = False
                rejection_reason = (
                    f"Sistem mendeteksi objek non-kucing: '{top1_clean}' ({top1_prob:.1f}%)."
                )

            # d) Fallback jika file bank OOD tidak tersedia
            if is_valid_subject and not has_ood_bank:
                is_non_primate_animal = (top1_idx < 398) and (top1_idx not in range(365, 385))
                if not (feline_score >= 5.0 or (is_non_primate_animal and total_animal_score >= 35.0)):
                    is_valid_subject = False
                    rejection_reason = (
                        f"Sistem mendeteksi objek non-kucing: '{top1_clean}'."
                    )

            return {
                "is_animal": is_valid_subject,
                "animal_score": round(total_animal_score, 1),
                "feline_score": round(feline_score, 1),
                "dog_score": round(dog_score, 1),
                "primate_score": round(primate_score, 1),
                "top1_label": top1_clean,
                "top1_prob": round(top1_prob, 1),
                "top_predictions": [l.replace("_", " ") for l in top_labels[:3]],
                "ood_similarity": round(ood_similarity, 3) if ood_similarity is not None else None,
                "ood_threshold": round(thr, 3),
                "rejection_reason": rejection_reason,
            }
        except Exception as e:
            print(f"[WARN] Error dalam detect_general_object: {e}")
            return {
                "is_animal": True,
                "animal_score": 50.0,
                "feline_score": 0.0,
                "dog_score": 0.0,
                "primate_score": 0.0,
                "top1_label": "error",
                "top1_prob": 0.0,
                "top_predictions": [],
                "ood_similarity": None,
                "ood_threshold": round(cls._ood_threshold, 3),
                "rejection_reason": None,
            }

    @classmethod
    def analyze_visual_features(cls, image: Image.Image) -> dict:
        """
        Menganalisis karakteristik spektrum warna biologis kulit dan bulu.
        """
        img = image.convert("RGB").resize((224, 224))
        arr = np.array(img, dtype=np.float32)

        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]

        y  = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

        skin_mask = (cr >= 128) & (cr <= 185) & (cb >= 70) & (cb <= 140)
        fur_warm = (r > g) & (g >= b * 0.7) & (r > 35) & (y > 30) & (y < 240)
        fur_neutral = (np.abs(r - g) < 25) & (np.abs(g - b) < 25) & (y >= 40) & (y <= 235)

        organic_mask = skin_mask | fur_warm | fur_neutral
        organic_ratio = float(np.mean(organic_mask)) * 100.0

        extreme_dark_ratio = float(np.mean(y < 20)) * 100.0
        extreme_bright_ratio = float(np.mean(y > 245)) * 100.0
        artificial_cold = float(np.mean((b > r * 1.3) & (b > g * 1.1) & (b > 60))) * 100.0

        std_per_channel = [float(np.std(r)), float(np.std(g)), float(np.std(b))]
        avg_std = float(np.mean(std_per_channel))

        is_visually_plausible = (
            organic_ratio >= cls.MIN_ORGANIC_RATIO and
            extreme_dark_ratio <= cls.MAX_EXTREME_DARK and
            extreme_bright_ratio <= cls.MAX_EXTREME_BRIGHT and
            artificial_cold <= cls.MAX_ARTIFICIAL_COLD and
            avg_std >= cls.MIN_TEXTURE_VARIATION
        )

        return {
            "organic_ratio": round(organic_ratio, 2),
            "extreme_dark_ratio": round(extreme_dark_ratio, 2),
            "extreme_bright_ratio": round(extreme_bright_ratio, 2),
            "artificial_cold": round(artificial_cold, 2),
            "texture_variation": round(avg_std, 2),
            "is_visually_plausible": is_visually_plausible,
        }

    @classmethod
    def validate_prediction_distribution(cls, probabilities: list) -> dict:
        """
        Menganalisis entropi dan margin distribusi probabilitas.
        """
        if not probabilities or len(probabilities) < 2:
            return {"is_confident": False, "reason": "Distribusi probabilitas tidak lengkap."}

        sorted_probs = sorted(probabilities, reverse=True)
        top1 = sorted_probs[0]
        top2 = sorted_probs[1]
        margin = top1 - top2

        total_p = sum(float(p) for p in probabilities if p > 0)
        entropy = 0.0
        if total_p > 0:
            for p in probabilities:
                if p > 0:
                    p_norm = float(p) / total_p
                    entropy -= p_norm * math.log(p_norm + 1e-12)

        is_confident = (top1 >= cls.MIN_MODEL_CONFIDENCE)

        return {
            "top_confidence": round(top1, 2),
            "runner_up_confidence": round(top2, 2),
            "margin": round(margin, 2),
            "entropy": round(entropy, 3),
            "is_confident": is_confident,
        }

    @classmethod
    def analyze_sharpness(cls, image: Image.Image) -> dict:
        """
        Mengukur ketajaman citra menggunakan Laplacian variance pada grayscale 224x224.
        """
        gray = np.array(image.convert("L").resize((224, 224)), dtype=np.float32)
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness_score = float(np.var(lap))
        return {
            "sharpness_score": round(sharpness_score, 1),
            "is_blurry": sharpness_score < cls.BLUR_WARNING_THRESHOLD,
        }

    @classmethod
    def evaluate(cls, image: Image.Image, probabilities: list) -> dict:
        """
        Evaluasi komprehensif:
        1. OOD feature-space + deteksi objek non-kucing/anjing/primata (ImageNet multi-output)
        2. Cek fitur spektrum warna biologis
        3. Cek distribusi probabilitas model & ketajaman gambar (peringatan kualitas non-blocking)
        """
        obj_detect = cls.detect_general_object(image)
        visual = cls.analyze_visual_features(image)
        dist = cls.validate_prediction_distribution(probabilities)
        sharpness = cls.analyze_sharpness(image)

        reasons = []
        is_valid_cat_skin = True

        # Tolak jika objek bukan kulit/bulu kucing (OOD similarity rendah / wajah manusia / benda mati / anjing)
        if not obj_detect["is_animal"]:
            is_valid_cat_skin = False
            reason_msg = obj_detect.get("rejection_reason")
            if reason_msg:
                reasons.append(reason_msg)
            else:
                top_obj = obj_detect["top1_label"]
                reasons.append(
                    f"Sistem mendeteksi objek non-kucing: '{top_obj}'. Foto bukan merupakan kulit atau bulu kucing."
                )

        # Tolak jika karakteristik visual tidak memenuhi kriteria organik
        if not visual["is_visually_plausible"]:
            is_valid_cat_skin = False
            if visual["organic_ratio"] < cls.MIN_ORGANIC_RATIO:
                reasons.append(
                    f"Spektrum warna dan tekstur kulit/bulu kucing tidak terdeteksi (rasio biologis: {visual['organic_ratio']}%)."
                )
            if visual["extreme_dark_ratio"] > cls.MAX_EXTREME_DARK:
                reasons.append(
                    f"Foto didominasi area gelap/bayangan ({visual['extreme_dark_ratio']}%), bukan foto area kulit kucing."
                )
            if visual["extreme_bright_ratio"] > cls.MAX_EXTREME_BRIGHT:
                reasons.append("Foto terlalu terang atau menyerupai dokumen/kertas putih.")
            if visual["artificial_cold"] > cls.MAX_ARTIFICIAL_COLD:
                reasons.append("Warna didominasi spektrum sintetis/buatan.")

        quality_warnings = []
        if sharpness["is_blurry"]:
            quality_warnings.append(
                "Foto terdeteksi kurang tajam atau agak buram (blur). Untuk hasil lebih konsisten, jaga jarak 10–20 cm dan pastikan fokus terkunci sebelum memotret."
            )

        margin = dist.get("margin", 100.0)
        top_conf = dist.get("top_confidence", 100.0)
        entropy = dist.get("entropy", 0.0)
        is_thin_margin = (margin < cls.LOW_MARGIN_THRESHOLD) or (top_conf < cls.LOW_CONFIDENCE_THRESHOLD)
        is_high_entropy = entropy > cls.HIGH_ENTROPY_THRESHOLD

        if is_thin_margin:
            quality_warnings.append(
                f"Selisih probabilitas antar kelas teratas cukup tipis (margin {margin}%, keyakinan {top_conf}%). Disarankan mengambil foto ulang lebih dekat pada area lesi dengan pencahayaan merata."
            )
        elif is_high_entropy:
            quality_warnings.append(
                "Distribusi probabilitas menyebar ke beberapa kelas. Pastikan area lesi kulit mengisi sebagian besar bingkai foto."
            )

        is_uncertain = is_thin_margin or is_high_entropy

        user_friendly_message = (
            "Foto tidak terdeteksi sebagai kulit kucing yang valid. "
            "Sistem AI mendeteksi bahwa gambar bukan merupakan area lesi kulit atau bulu kucing "
            "(misalnya wajah manusia, kertas/buku, kardus, kendaraan, jalanan, atau benda mati). "
            "Mohon arahkan kamera jarak dekat (close-up) ke area kulit kucing yang ingin diperiksa."
        )

        return {
            "is_valid_cat_skin": is_valid_cat_skin,
            "user_friendly_message": user_friendly_message,
            "reasons": reasons,
            "object_detection": obj_detect,
            "visual_analysis": visual,
            "distribution_analysis": dist,
            "sharpness_analysis": sharpness,
            "quality_warnings": quality_warnings,
            "is_uncertain": is_uncertain,
        }
