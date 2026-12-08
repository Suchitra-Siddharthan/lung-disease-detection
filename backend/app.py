import os
import time
import uuid
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from xai_explanations import (
    generate_lime_explanation,
    generate_rf_treeshap_explanation,
)

try:
    import joblib  # type: ignore
except Exception:  # pragma: no cover
    joblib = None  # type: ignore

from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern


CLASSES = ['COVID', 'Normal', 'Pneumonia']
MODEL_KEYS = ["svm", "rf", "knn"]
MODEL_DISPLAY_NAMES = {
    "svm": "SVM",
    "rf": "Random Forest",
    "knn": "KNN",
}


def _load_pickle(path: str):
    if joblib is not None:
        return joblib.load(path)
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def preprocess_image_bgr_to_gray_norm(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Invalid image.")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32) / 255.0
    return gray


def extract_glcm_features(gray_norm: np.ndarray, levels: int = 16) -> np.ndarray:
    img_uint8 = np.clip(gray_norm * 255.0, 0, 255).astype(np.uint8)
    step = max(1, 256 // levels)
    img_q = (img_uint8 // step).astype(np.uint8)
    img_q = np.clip(img_q, 0, levels - 1)

    distances = [1, 2, 3]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        img_q,
        distances=distances,
        angles=angles,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    feats = []
    for p in props:
        v = graycoprops(glcm, p)  # shape: (len(distances), len(angles))
        feats.append(v.mean())
        feats.append(v.std())
    return np.array(feats, dtype=np.float32)


def extract_lbp_features(gray_norm: np.ndarray, radius: int = 2, n_points: int = 16) -> np.ndarray:
    """
    LBP configuration aligned to training: uniform LBP with P=16 -> (P + 2) = 18 bins.
    This matches the saved scaler/models feature size (26274).
    """
    img_uint8 = np.clip(gray_norm * 255.0, 0, 255).astype(np.uint8)
    lbp = local_binary_pattern(img_uint8, n_points, radius, method="uniform")
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-8)
    return hist


def extract_hog_features(gray_norm: np.ndarray) -> np.ndarray:
    feats = hog(
        gray_norm,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True,
    )
    return feats.astype(np.float32)


def extract_features(gray_norm: np.ndarray) -> np.ndarray:
    glcm_f = extract_glcm_features(gray_norm)
    lbp_f = extract_lbp_features(gray_norm)
    hog_f = extract_hog_features(gray_norm)
    return np.concatenate([glcm_f, lbp_f, hog_f], axis=0)


def _safe_proba_dict(proba_vec: np.ndarray, classes=None) -> Dict[str, float]:
    proba_vec = np.asarray(proba_vec).reshape(-1)
    out: Dict[str, float] = {}
    labels = [str(label) for label in classes] if classes is not None else CLASSES
    for i, name in enumerate(labels):
        out[name] = float(proba_vec[i]) if i < proba_vec.shape[0] else 0.0
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = x - float(np.max(x))
    e = np.exp(x)
    return e / (float(np.sum(e)) + 1e-8)


def predict_with_model(model, model_input: np.ndarray) -> Tuple[int, str, Dict[str, float] | None]:
    pred = model.predict(model_input)

    label = str(pred[0])

    if hasattr(model, "classes_"):
        classes = [str(value) for value in model.classes_]
        idx = classes.index(label)
    else:
        classes = CLASSES
        idx = -1
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            p = model.predict_proba(model_input)[0]
            proba = _safe_proba_dict(p, classes)
        except Exception:
            proba = None
    elif hasattr(model, "decision_function"):
        try:
            df = model.decision_function(model_input)
            df = np.asarray(df)
            if df.ndim == 1 and df.shape[0] == len(classes):
                p = _softmax(df)
                proba = _safe_proba_dict(p)
            elif df.ndim == 2 and df.shape[1] == len(classes):
                p = _softmax(df[0])
                proba = _safe_proba_dict(p, classes)
        except Exception:
            proba = None
    return idx, label, proba

def get_feature_contributions(feats: np.ndarray):
    # Based on your extraction:
    # GLCM → first 12 values (6 props × mean + std)
    # LBP → next 18 values
    # HOG → remaining

    glcm = feats[:12]
    lbp = feats[12:30]
    hog = feats[30:]

    texture = float(np.mean(glcm))
    pattern = float(np.mean(lbp))
    structure = float(np.mean(hog))

    # normalize to 0–1 range (simple scaling)
    total = texture + pattern + structure + 1e-8

    return {
        "texture": texture / total,
        "pattern": pattern / total,
        "structure": structure / total,
    }


# -------- EXPLANATION --------
def generate_explanation(prediction, feature_data):

    t = feature_data["texture"]
    p = feature_data["pattern"]
    s = feature_data["structure"]

    explanation = f"The model predicts {prediction} as "

    # Base interpretation
    if prediction == "Normal":
        explanation += (
            "the chest X-ray exhibits strong texture consistency with minimal abnormalities. "
        )
    elif prediction == "Pneumonia":
        explanation += (
            "the image shows texture irregularities and structural distortions associated with lung infection. "
        )
    elif prediction == "COVID":
        explanation += (
            "the image reflects diffuse texture changes and structural variations commonly seen in viral infections. "
        )

    # Feature-based reasoning
    explanation += (
        f"The GLCM (texture) contribution is {t:.2f}, "
        f"LBP (pattern) is {p:.2f}, and "
        f"HOG (structure) is {s:.2f}. "
    )

    if t > p and t > s:
        explanation += "Texture features dominate, indicating intensity-based variations in lung tissue. "
    elif p > t and p > s:
        explanation += "Local pattern variations dominate, indicating micro-level irregularities. "
    else:
        explanation += "Structural features dominate, indicating shape and boundary distortions. "

    explanation += "These combined feature patterns support the predicted diagnosis."

    return explanation
    t = feature_data["texture"]
    p = feature_data["pattern"]
    s = feature_data["structure"]

    explanation = f"The model predicts {prediction} based on "

    parts = []

    if t >= max(p, s):
        parts.append("dominant texture variations (GLCM)")
    if p >= max(t, s):
        parts.append("significant local pattern changes (LBP)")
    if s >= max(t, p):
        parts.append("structural abnormalities (HOG)")

    if not parts:
        parts.append("balanced feature contributions")

    explanation += " and ".join(parts) + "."
    return explanation



def create_app(
    model_dir_override: Optional[str] = None,
) -> Flask:
    app = Flask(__name__)
    CORS(app)

    here = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.abspath(
        model_dir_override or os.path.join(here, "..", "model")
    )
    scaler: Optional[object] = None
    models: Dict[str, object] = {}
    shap_explainers: Dict[str, object] = {}
    prediction_contexts: Dict[str, Dict[str, object]] = {}

    scaler_path = next(
        (
            path
            for path in (
                os.path.join(model_dir, "scaler.pkl"),
                os.path.join(model_dir, "scaler (1).pkl"),
            )
            if os.path.exists(path)
        ),
        None,
    )
    if scaler_path:
        try:
            scaler = _load_pickle(scaler_path)
        except Exception:
            app.logger.exception("Failed to load the feature scaler.")
    else:
        app.logger.error("Feature scaler is not available.")

    model_paths = {
        "svm": os.path.join(model_dir, "svm_model.pkl"),
        "rf": os.path.join(model_dir, "rf_model.pkl"),
        "knn": os.path.join(model_dir, "knn_model.pkl"),
    }
    for key, path in model_paths.items():
        if not os.path.exists(path):
            continue
        try:
            models[key] = _load_pickle(path)
        except Exception:
            app.logger.exception("Failed to load model %s.", key)

    def prepare_model_input(model_key: str, features: np.ndarray) -> np.ndarray:
        if model_key == "knn":
            if scaler is None:
                raise RuntimeError("The feature scaler is unavailable.")
            return scaler.transform(features)
        return features

    def probability_function(model: object) -> Callable[[np.ndarray], np.ndarray]:
        def predict_probabilities(model_inputs: np.ndarray) -> np.ndarray:
            model_inputs = np.asarray(model_inputs)
            if hasattr(model, "predict_proba"):
                return np.asarray(model.predict_proba(model_inputs), dtype=np.float64)
            if hasattr(model, "decision_function"):
                decision = np.asarray(model.decision_function(model_inputs))
                if decision.ndim == 1:
                    binary_scores = np.column_stack((-decision, decision))
                    return np.vstack([_softmax(row) for row in binary_scores])
                return np.vstack([_softmax(row) for row in decision])
            raise RuntimeError("The model does not provide class probabilities.")

        return predict_probabilities

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"}), 200

    @app.post("/predict")
    def predict():
        if not models:
            return (
                jsonify(
                    {
                        "error": "Prediction models are unavailable.",
                    }
                ),
                503,
            )
        file = request.files.get("file") or request.files.get("image")
        if file is None:
            return jsonify({"error": "No image uploaded. Use form-data key 'file'."}), 400

        data = file.read()
        if not data:
            return jsonify({"error": "Empty file."}), 400

        img_arr = np.frombuffer(data, dtype=np.uint8)
        img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({"error": "Could not decode image. Upload a valid PNG/JPG."}), 400

        requested = (
            (request.form.get("model") or request.args.get("model") or "all")
            .strip()
            .lower()
        )
        if requested == "all":
            selected_keys = [k for k in MODEL_KEYS if k in models]
        else:
            selected_keys = [requested]
        selected_keys = [k for k in selected_keys if k in models]
        if not selected_keys:
            return (
                jsonify(
                    {
                        "error": "Requested model not available.",
                        "available_models": sorted(list(models.keys())),
                    }
                ),
                400,
            )

        try:
            gray_norm = preprocess_image_bgr_to_gray_norm(img_bgr)
            feats = extract_features(gray_norm)
            feature_data = get_feature_contributions(feats)
        except Exception:
            app.logger.exception("Image preprocessing or feature extraction failed.")
            return jsonify({"error": "Image preprocessing or feature extraction failed."}), 500

        results: Dict[str, Dict[str, object]] = {}
        context_results: Dict[str, object] = {}
        for k in selected_keys:
            model = models[k]
            predict_probabilities = probability_function(model)
            try:
                model_input = prepare_model_input(k, feats.reshape(1, -1))
                model_classes = [
                    str(value) for value in getattr(model, "classes_", CLASSES)
                ]
                idx, label, proba = predict_with_model(model, model_input)
                r: Dict[str, object] = {"class_index": idx, "class_name": label}
                if proba is not None:
                    r["probabilities"] = proba
                results[k] = r
            except Exception:
                app.logger.exception("Prediction failed for model %s.", k)
                results[k] = {"error": "This model could not produce a prediction."}
                continue

            context_results[k] = {"prediction": label, "probabilities": proba}
        # -------- FINAL PREDICTION --------
        if len(selected_keys) == 1:
            # single model selected
            model_key = selected_keys[0]
            prediction = results[model_key].get("class_name", "Unknown")

        else:
            # multiple models (all) → average probabilities
            avg_probs = {c: 0 for c in CLASSES}
            count = 0

            for r in results.values():
                probs = r.get("probabilities")
                if probs:
                    for c in CLASSES:
                        avg_probs[c] += probs.get(c, 0)
                    count += 1

            if count:
                for c in CLASSES:
                    avg_probs[c] /= count
                prediction = max(avg_probs, key=avg_probs.get)
            else:
                prediction = "Unknown"

        # Simple "insights": average probabilities across models (when available)
        probs_list = [r.get("probabilities") for r in results.values() if isinstance(r, dict)]
        probs_list = [p for p in probs_list if isinstance(p, dict)]
        insights = None
        if probs_list:
            avg: Dict[str, float] = {c: 0.0 for c in CLASSES}
            for p in probs_list:
                for c in CLASSES:
                    avg[c] += float(p.get(c, 0.0))
            for c in CLASSES:
                avg[c] /= max(1, len(probs_list))
            insights = {"average_probabilities": avg}

        context_id = uuid.uuid4().hex
        prediction_contexts[context_id] = {
            "created": time.time(), "features": feats.copy(),
            "selected": [k for k in selected_keys if k in context_results],
            "results": context_results,
        }
        for key, value in list(prediction_contexts.items()):
            if time.time() - float(value["created"]) > 1800:
                prediction_contexts.pop(key, None)
        while len(prediction_contexts) > 128:
            oldest = min(prediction_contexts, key=lambda key: prediction_contexts[key]["created"])
            prediction_contexts.pop(oldest, None)

        resp = {
            "classes": CLASSES,
            "available_models": sorted(list(models.keys())),
            "results": results,
            "prediction_context": context_id,
            "features": feature_data,
        }
        if insights is not None:
            resp["feature_insights"] = insights
        return jsonify(resp), 200

    @app.post("/explain")
    def explain():
        body = request.get_json(silent=True) or {}
        context_id = body.get("prediction_context")
        context = prediction_contexts.get(context_id) if isinstance(context_id, str) else None
        if not context or time.time() - float(context["created"]) > 1800:
            if isinstance(context_id, str):
                prediction_contexts.pop(context_id, None)
            return jsonify({"error": "Prediction context expired. Run prediction again."}), 410

        features = np.asarray(context["features"], dtype=np.float32).reshape(1, -1)
        explanations: Dict[str, Dict[str, object]] = {}
        for key in context["selected"]:
            model = models.get(key)
            saved = context["results"].get(key, {})
            predicted_class = saved.get("prediction")
            model_input = prepare_model_input(key, features)
            predict_probabilities = probability_function(model)
            model_classes = [str(value) for value in getattr(model, "classes_", CLASSES)]
            current: Dict[str, object] = {"prediction": predicted_class}
            try:
                lime_result = generate_lime_explanation(
                    model_key=key, model=model, model_input=model_input[0],
                    model_classes=model_classes, scaler=scaler,
                    predict_probabilities=predict_probabilities,
                    expected_prediction=predicted_class,
                    expected_probabilities=predict_probabilities(model_input)[0],
                )
                fidelity = float(lime_result.get("fidelity", -1))
                if fidelity < 0.5:
                    current["lime"] = {"available": False, "status": "low_fidelity",
                        "fidelity": fidelity,
                        "message": "LIME's local fit was too weak to support a dependable explanation for this image."}
                else:
                    lime_result["status"] = "available"
                    lime_result["message"] = "The model's prediction was influenced by the extracted image feature groups shown below."
                    current["lime"] = lime_result
            except Exception:
                app.logger.exception("LIME explanation failed for %s", key)
                current["lime"] = {"available": False, "status": "failed", "message": "LIME could not produce an explanation for this image."}

            if key == "rf":
                try:
                    if str(model.predict(model_input)[0]) != predicted_class:
                        raise ValueError("Current model prediction differs from the saved prediction context.")
                    if "rf" not in shap_explainers:
                        import shap
                        shap_explainers["rf"] = shap.TreeExplainer(model)
                    shap_result = generate_rf_treeshap_explanation(
                        explainer=shap_explainers["rf"], model_input=model_input[0],
                        model_classes=model_classes, predicted_class=predicted_class,
                        predict_probabilities=predict_probabilities)
                    shap_result["status"] = "available"
                    shap_result["message"] = "TreeSHAP values passed class-probability additivity validation."
                    current["shap"] = shap_result
                except Exception:
                    app.logger.exception("TreeSHAP explanation failed for RF")
                    current["shap"] = {"available": False, "status": "failed", "message": "Random Forest TreeSHAP could not be validated for this image."}
            elif key == "svm":
                current["shap"] = {"available": False, "status": "not_supported", "message": "SVM SHAP is unavailable: full-feature KernelSHAP is impractical, and no reduced explanation has passed per-image validation."}
            else:
                current["shap"] = {"available": False, "status": "not_supported", "message": "KNN SHAP is disabled because the existing approximation did not reliably reproduce predictions."}
            explanations[key] = current
        return jsonify({"explanations": explanations}), 200

    def get_valid_prediction_context(body):
        context_id = body.get("prediction_context")
        context = prediction_contexts.get(context_id) if isinstance(context_id, str) else None
        if not context or time.time() - float(context["created"]) > 1800:
            if isinstance(context_id, str):
                prediction_contexts.pop(context_id, None)
            return None
        return context

    @app.post("/explain/prepare")
    def prepare_explanation():
        body = request.get_json(silent=True) or {}
        context = get_valid_prediction_context(body)
        if context is None:
            return jsonify({"error": "Prediction context expired. Run prediction again."}), 410
        selected = context["selected"]
        return jsonify({
            "selected_models": selected,
            "predictions": {
                key: context["results"][key]["prediction"] for key in selected
            },
            "supported_methods": {
                key: {"lime": True, "shap": key == "rf"} for key in selected
            },
        }), 200

    @app.post("/explain/method")
    def explain_method():
        body = request.get_json(silent=True) or {}
        context = get_valid_prediction_context(body)
        if context is None:
            return jsonify({"error": "Prediction context expired. Run prediction again."}), 410
        key = body.get("model")
        method = body.get("method")
        if key not in context["selected"] or key not in models:
            return jsonify({"error": "Requested model was not selected for this prediction."}), 400
        if method not in ("lime", "shap"):
            return jsonify({"error": "Requested explanation method is invalid."}), 400

        predicted_class = context["results"][key]["prediction"]
        if method == "shap" and key != "rf":
            reason = (
                "SVM SHAP is unavailable: full-feature KernelSHAP is impractical, "
                "and no reduced-feature explanation has passed per-image validation."
                if key == "svm" else
                "KNN SHAP is disabled because the previous approximation did not reliably reproduce predictions."
            )
            return jsonify({"model": key, "method": method, "explanation": {
                "available": False, "status": "not_supported", "message": reason,
            }}), 200

        features = np.asarray(context["features"], dtype=np.float32).reshape(1, -1)
        model = models[key]
        model_input = prepare_model_input(key, features)
        predict_probabilities = probability_function(model)
        model_classes = [str(value) for value in getattr(model, "classes_", CLASSES)]
        if method == "lime":
            try:
                result = generate_lime_explanation(
                    model_key=key, model=model, model_input=model_input[0],
                    model_classes=model_classes, scaler=scaler,
                    predict_probabilities=predict_probabilities,
                    expected_prediction=predicted_class,
                    expected_probabilities=predict_probabilities(model_input)[0],
                )
                fidelity = float(result.get("fidelity", -1))
                if fidelity < 0.5:
                    result = {"available": False, "status": "low_fidelity",
                              "fidelity": fidelity,
                              "message": "LIME's local fit was too weak to support a dependable explanation for this image."}
                else:
                    result["status"] = "available"
                    result["message"] = "The model's prediction was influenced by the extracted image feature groups shown below."
            except Exception:
                app.logger.exception("LIME explanation failed for %s", key)
                result = {"available": False, "status": "failed",
                          "message": "LIME could not produce an explanation for this image."}
        else:
            try:
                if str(model.predict(model_input)[0]) != predicted_class:
                    raise ValueError("Current model prediction differs from the saved prediction context.")
                if "rf" not in shap_explainers:
                    import shap
                    shap_explainers["rf"] = shap.TreeExplainer(model)
                result = generate_rf_treeshap_explanation(
                    explainer=shap_explainers["rf"], model_input=model_input[0],
                    model_classes=model_classes, predicted_class=predicted_class,
                    predict_probabilities=predict_probabilities,
                )
                result["status"] = "available"
                result["message"] = "TreeSHAP values passed class-probability additivity validation."
            except Exception:
                app.logger.exception("TreeSHAP explanation failed for RF")
                result = {"available": False, "status": "failed",
                          "message": "Random Forest TreeSHAP could not be validated for this image."}

        return jsonify({"model": key, "method": method, "explanation": result}), 200

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

