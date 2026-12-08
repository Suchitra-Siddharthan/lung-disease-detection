import os
from typing import Callable, Dict, Sequence

import numpy as np


FEATURE_COUNT = 26274
GROUPS = (
    ("GLCM (Texture)", 0, 12),
    ("LBP (Local Patterns)", 12, 30),
    ("HOG (Shape/Edges)", 30, FEATURE_COUNT),
)
GROUP_DESCRIPTIONS = {
    "GLCM (Texture)": "Texture patterns and intensity relationships",
    "LBP (Local Patterns)": "Local texture patterns",
    "HOG (Shape/Edges)": "Shape, gradient, and edge patterns",
}


def _group_totals(contributions: Sequence[Dict[str, object]], value_key: str) -> list:
    totals = {name: 0.0 for name, _, _ in GROUPS}
    for item in contributions:
        totals[str(item["group"])] += float(item[value_key])
    return [{"group": name, "description": GROUP_DESCRIPTIONS[name], "value": value}
            for name, value in totals.items() if value != 0.0]
GLCM_NAMES = (
    "GLCM contrast mean",
    "GLCM contrast standard deviation",
    "GLCM dissimilarity mean",
    "GLCM dissimilarity standard deviation",
    "GLCM homogeneity mean",
    "GLCM homogeneity standard deviation",
    "GLCM energy mean",
    "GLCM energy standard deviation",
    "GLCM correlation mean",
    "GLCM correlation standard deviation",
    "GLCM ASM mean",
    "GLCM ASM standard deviation",
)


def feature_metadata(index: int) -> Dict[str, object]:
    if index < 0 or index >= FEATURE_COUNT:
        raise ValueError("Feature index is outside the extracted feature vector.")
    for group, start, end in GROUPS:
        if start <= index < end:
            if index < 12:
                name = GLCM_NAMES[index]
            elif index < 30:
                name = f"LBP histogram bin {index - 12}"
            else:
                name = f"HOG feature {index - 30}"
            return {"index": index, "name": name, "group": group}
    raise ValueError("Feature group is not defined.")


def _positive_env_int(name: str, default: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(1, min(value, maximum))


def generate_lime_explanation(
    model_key: str,
    model: object,
    model_input: np.ndarray,
    model_classes: Sequence[str],
    scaler: object,
    predict_probabilities: Callable[[np.ndarray], np.ndarray],
    expected_prediction: str,
    expected_probabilities: np.ndarray,
) -> Dict[str, object]:
    from lime.lime_tabular import LimeTabularExplainer

    row = np.asarray(model_input, dtype=np.float64).reshape(-1)
    if row.size != FEATURE_COUNT:
        raise ValueError("Unexpected feature vector size.")

    labels = [str(label) for label in model_classes]
    if expected_prediction not in labels:
        raise ValueError("Predicted class is not present in the model classes.")

    expected = np.asarray(expected_probabilities, dtype=np.float64).reshape(-1)
    actual_probabilities = np.asarray(
        predict_probabilities(row.reshape(1, -1)), dtype=np.float64
    )[0]
    actual_prediction = str(model.predict(row.reshape(1, -1))[0])
    if (
        actual_prediction != expected_prediction
        or actual_probabilities.shape != expected.shape
        or not np.allclose(actual_probabilities, expected, rtol=1e-7, atol=1e-9)
    ):
        raise ValueError("LIME input does not reproduce the original model prediction.")

    background_size = _positive_env_int("XAI_LIME_BACKGROUND_SIZE", 64, 512)
    sample_count = _positive_env_int("XAI_LIME_NUM_SAMPLES", 256, 2048)
    top_features = _positive_env_int("XAI_LIME_TOP_FEATURES", 10, 30)
    random_state = int(np.random.SeedSequence().generate_state(1)[0])
    rng = np.random.default_rng(random_state)

    if model_key == "knn":
        background = rng.normal(0.0, 1.0, size=(background_size, FEATURE_COUNT))
    else:
        means = np.asarray(scaler.mean_, dtype=np.float64)
        scales = np.asarray(scaler.scale_, dtype=np.float64)
        if means.size != FEATURE_COUNT or scales.size != FEATURE_COUNT:
            raise ValueError("Scaler statistics do not match the extracted features.")
        raw_background = rng.normal(
            means, scales, size=(background_size, FEATURE_COUNT)
        )
        background = raw_background

    feature_names = [feature_metadata(index)["name"] for index in range(FEATURE_COUNT)]
    explainer = LimeTabularExplainer(
        training_data=background,
        feature_names=feature_names,
        class_names=labels,
        mode="classification",
        feature_selection="highest_weights",
        discretize_continuous=False,
        sample_around_instance=True,
        random_state=random_state,
    )
    target_index = labels.index(expected_prediction)
    explanation = explainer.explain_instance(
        row,
        predict_probabilities,
        labels=(target_index,),
        num_features=top_features,
        num_samples=sample_count,
    )

    contributions = []
    for index, weight in explanation.local_exp[target_index]:
        item = feature_metadata(int(index))
        contributions.append({**item, "weight": float(weight)})
    contributions.sort(key=lambda item: abs(float(item["weight"])), reverse=True)

    return {
        "available": True,
        "method": "LIME",
        "predicted_class": expected_prediction,
        "prediction_matches": True,
        "fidelity": float(explanation.score),
        "features": contributions,
        "groups": _group_totals(contributions, "weight"),
        "sample_count": sample_count,
        "background_size": background_size,
        "background_note": (
            "The local neighborhood uses synthetic samples from the fitted scaler "
            "statistics; it does not preserve feature correlations."
        ),
    }


def generate_rf_treeshap_explanation(
    explainer: object,
    model_input: np.ndarray,
    model_classes: Sequence[str],
    predicted_class: str,
    predict_probabilities: Callable[[np.ndarray], np.ndarray],
) -> Dict[str, object]:
    row = np.asarray(model_input, dtype=np.float64).reshape(1, -1)
    if row.shape[1] != FEATURE_COUNT:
        raise ValueError("Unexpected feature vector size.")

    labels = [str(label) for label in model_classes]
    class_index = labels.index(predicted_class)
    shap_values = explainer.shap_values(row)

    if isinstance(shap_values, list):
        values = np.asarray(shap_values[class_index], dtype=np.float64).reshape(-1)
        base_values = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
        base_value = float(base_values[class_index])
    else:
        values_array = np.asarray(shap_values, dtype=np.float64)
        if values_array.ndim == 3 and values_array.shape[0] == 1:
            values = values_array[0, :, class_index]
        elif values_array.ndim == 3 and values_array.shape[1] == 1:
            values = values_array[class_index, 0, :]
        elif values_array.ndim == 2 and values_array.shape[0] == 1:
            values = values_array[0]
        else:
            raise ValueError("TreeSHAP returned an unsupported output shape.")

        base_values = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
        base_value = float(
            base_values[class_index] if base_values.size > 1 else base_values[0]
        )

    if values.size != FEATURE_COUNT or not np.isfinite(values).all():
        raise ValueError("TreeSHAP returned invalid feature contributions.")

    probabilities = np.asarray(predict_probabilities(row), dtype=np.float64)[0]
    prediction_probability = float(probabilities[class_index])
    reconstructed_probability = base_value + float(values.sum())
    if not np.isclose(
        reconstructed_probability, prediction_probability, rtol=1e-3, atol=1e-3
    ):
        raise ValueError("TreeSHAP additivity validation failed.")

    order = np.argsort(np.abs(values))[-10:][::-1]
    features = []
    for index in order:
        item = feature_metadata(int(index))
        features.append({**item, "value": float(values[index])})

    return {
        "available": True,
        "method": "TreeSHAP",
        "predicted_class": predicted_class,
        "prediction_probability": prediction_probability,
        "base_value": base_value,
        "reconstructed_probability": reconstructed_probability,
        "additivity_validated": True,
        "features": features,
        "groups": _group_totals(
            [{"group": feature_metadata(i)["group"], "value": float(values[i])}
             for i in range(FEATURE_COUNT)], "value"),
    }
