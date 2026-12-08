import os
import sys
import tempfile
import types
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import app as backend_app
from xai_explanations import (
    FEATURE_COUNT,
    feature_metadata,
    generate_lime_explanation,
    generate_rf_treeshap_explanation,
)


MODEL_CLASSES = ["COVID", "Normal", "Pneumonia"]


class FakeScaler:
    mean_ = np.zeros(FEATURE_COUNT)
    scale_ = np.ones(FEATURE_COUNT)

    def transform(self, values):
        return np.asarray(values) + 3


class FakeModel:
    classes_ = np.asarray(MODEL_CLASSES)

    def __init__(self, predicted_class, probabilities):
        self.predicted_class = predicted_class
        self.probabilities = np.asarray(probabilities, dtype=np.float64)
        self.last_input = None

    def predict(self, values):
        self.last_input = np.asarray(values).copy()
        return np.asarray([self.predicted_class] * len(values))

    def predict_proba(self, values):
        self.last_input = np.asarray(values).copy()
        return np.tile(self.probabilities, (len(values), 1))


class LimeTestModel:
    classes_ = np.asarray(MODEL_CLASSES)

    def predict(self, values):
        return np.where(np.asarray(values)[:, 0] > 0, "Normal", "COVID")

    def predict_proba(self, values):
        positive = 1 / (1 + np.exp(-np.asarray(values)[:, 0]))
        return np.column_stack((1 - positive, positive, np.zeros(len(positive))))


class XaiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        model_dir = os.path.join(self.temp_dir.name, "models")
        os.makedirs(model_dir)
        for filename in (
            "scaler.pkl",
            "svm_model.pkl",
            "rf_model.pkl",
            "knn_model.pkl",
        ):
            open(os.path.join(model_dir, filename), "wb").close()

        self.scaler = FakeScaler()
        self.models = {
            "svm": FakeModel("COVID", [0.8, 0.1, 0.1]),
            "rf": FakeModel("Normal", [0.1, 0.8, 0.1]),
            "knn": FakeModel("Pneumonia", [0.1, 0.1, 0.8]),
        }

        def fake_load(path):
            name = os.path.basename(path)
            if name.startswith("scaler"):
                return self.scaler
            return self.models[name.removesuffix("_model.pkl")]

        with patch.object(backend_app, "_load_pickle", side_effect=fake_load):
            self.flask_app = backend_app.create_app(
                model_dir_override=model_dir,
            )
        self.flask_app.config.update(TESTING=True)
        self.client = self.flask_app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _post_prediction(self, selected_model, features):
        with (
            patch.object(backend_app, "preprocess_image_bgr_to_gray_norm", return_value=np.zeros((224, 224), dtype=np.float32)),
            patch.object(backend_app, "extract_features", return_value=features) as extract,
            patch.object(backend_app, "generate_lime_explanation") as lime,
            patch.object(backend_app, "generate_rf_treeshap_explanation") as shap,
            patch.object(backend_app.cv2, "imdecode", return_value=np.zeros((8, 8, 3), dtype=np.uint8)),
        ):
            response = self.client.post("/predict", data={"file": (BytesIO(b"image-bytes"), "image.png"), "model": selected_model}, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(extract.call_count, 1)
        lime.assert_not_called()
        shap.assert_not_called()
        return response.get_json()

    def test_prediction_does_not_run_explanations(self):
        response = self._post_prediction("svm", np.zeros(FEATURE_COUNT, dtype=np.float32))
        self.assertEqual(response["results"]["svm"]["class_name"], "COVID")
        self.assertNotIn("explanations", response)
        self.assertTrue(response["prediction_context"])

    def test_explanation_uses_server_context_and_hides_low_fidelity_lime(self):
        features = np.zeros(FEATURE_COUNT, dtype=np.float32)
        prediction = self._post_prediction("knn", features)
        calls = []
        def fake_lime(**kwargs):
            calls.append((kwargs["model_key"], kwargs["model_input"].copy()))
            return {"available": True, "method": "LIME", "prediction_matches": True, "fidelity": .1, "features": []}
        with patch.object(backend_app, "generate_lime_explanation", side_effect=fake_lime):
            response = self.client.post("/explain", json={"prediction_context": prediction["prediction_context"]})
        self.assertEqual(response.status_code, 200)
        explanation = response.get_json()["explanations"]["knn"]
        self.assertFalse(explanation["lime"]["available"])
        self.assertEqual(explanation["lime"]["status"], "low_fidelity")
        self.assertFalse(explanation["shap"]["available"])
        np.testing.assert_array_equal(calls[0][1], features + 3)

    def test_all_model_prediction_retains_original_input_mapping(self):
        features = np.arange(FEATURE_COUNT, dtype=np.float32)
        response = self._post_prediction("all", features)
        self.assertEqual(set(response["results"]), {"svm", "rf", "knn"})
        np.testing.assert_array_equal(self.models["svm"].last_input, features.reshape(1, -1))
        np.testing.assert_array_equal(self.models["rf"].last_input, features.reshape(1, -1))
        np.testing.assert_array_equal(self.models["knn"].last_input, features.reshape(1, -1) + 3)

    def test_lime_failure_does_not_prevent_rf_shap(self):
        prediction = self._post_prediction("rf", np.zeros(FEATURE_COUNT, dtype=np.float32))
        shap_module = types.SimpleNamespace(TreeExplainer=lambda _model: object())
        with patch.object(backend_app, "generate_lime_explanation", side_effect=RuntimeError("lime failed")), patch.object(backend_app, "generate_rf_treeshap_explanation", return_value={"available": True, "additivity_validated": True}):
            with patch.dict(sys.modules, {"shap": shap_module}):
                response = self.client.post("/explain", json={"prediction_context": prediction["prediction_context"]})
        result = response.get_json()["explanations"]["rf"]
        self.assertFalse(result["lime"]["available"])
        self.assertTrue(result["shap"]["available"])

    def test_all_model_explanations_follow_supported_method_matrix(self):
        prediction = self._post_prediction("all", np.zeros(FEATURE_COUNT, dtype=np.float32))
        shap_module = types.SimpleNamespace(TreeExplainer=lambda _model: object())
        lime_result = {"available": True, "fidelity": .2, "features": []}
        shap_result = {"available": True, "additivity_validated": True, "groups": []}
        with patch.object(backend_app, "generate_lime_explanation", return_value=lime_result), patch.object(backend_app, "generate_rf_treeshap_explanation", return_value=shap_result), patch.dict(sys.modules, {"shap": shap_module}):
            response = self.client.post("/explain", json={"prediction_context": prediction["prediction_context"]})
        results = response.get_json()["explanations"]
        self.assertEqual(set(results), {"svm", "rf", "knn"})
        self.assertEqual(results["rf"]["shap"]["status"], "available")
        self.assertFalse(results["svm"]["shap"]["available"])
        self.assertFalse(results["knn"]["shap"]["available"])
        self.assertFalse(results["svm"]["lime"]["available"])

    def test_invalid_explanation_context_is_rejected(self):
        self.assertEqual(self.client.post("/explain", json={"prediction_context": "invalid"}).status_code, 410)

    def test_guided_explain_api_prepares_context_and_runs_one_method(self):
        features = np.zeros(FEATURE_COUNT, dtype=np.float32)
        prediction = self._post_prediction("svm", features)
        context_id = prediction["prediction_context"]
        prepared = self.client.post("/explain/prepare", json={"prediction_context": context_id})
        self.assertEqual(prepared.status_code, 200)
        self.assertEqual(prepared.get_json()["selected_models"], ["svm"])
        self.assertFalse(prepared.get_json()["supported_methods"]["svm"]["shap"])

        with patch.object(backend_app, "generate_lime_explanation", return_value={
            "available": True, "fidelity": 0.8, "groups": [],
        }) as lime:
            result = self.client.post("/explain/method", json={
                "prediction_context": context_id, "model": "svm", "method": "lime",
            })
        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.get_json()["explanation"]["available"])
        lime.assert_called_once()
        np.testing.assert_array_equal(lime.call_args.kwargs["model_input"], features)

    def test_guided_explain_api_rejects_unselected_model(self):
        prediction = self._post_prediction("svm", np.zeros(FEATURE_COUNT, dtype=np.float32))
        response = self.client.post("/explain/method", json={
            "prediction_context": prediction["prediction_context"],
            "model": "rf", "method": "shap",
        })
        self.assertEqual(response.status_code, 400)

    def test_feature_group_boundaries(self):
        self.assertEqual(feature_metadata(11)["group"], "GLCM (Texture)")
        self.assertEqual(feature_metadata(12)["group"], "LBP (Local Patterns)")
        self.assertEqual(feature_metadata(30)["group"], "HOG (Shape/Edges)")
        self.assertEqual(feature_metadata(26273)["group"], "HOG (Shape/Edges)")

    def test_treeshap_requires_class_probability_additivity(self):
        values = np.zeros((1, FEATURE_COUNT, 3), dtype=np.float64)
        values[0, 12, 1] = 0.2
        explainer = types.SimpleNamespace(
            shap_values=lambda _row: values,
            expected_value=np.asarray([0.2, 0.5, 0.1]),
        )
        probabilities = lambda _row: np.asarray([[0.2, 0.7, 0.1]])
        result = generate_rf_treeshap_explanation(
            explainer=explainer,
            model_input=np.zeros(FEATURE_COUNT),
            model_classes=MODEL_CLASSES,
            predicted_class="Normal",
            predict_probabilities=probabilities,
        )
        self.assertTrue(result["additivity_validated"])
        self.assertEqual(result["features"][0]["group"], "LBP (Local Patterns)")

        bad_explainer = types.SimpleNamespace(
            shap_values=lambda _row: values,
            expected_value=np.asarray([0.2, 0.1, 0.1]),
        )
        with self.assertRaisesRegex(ValueError, "additivity validation"):
            generate_rf_treeshap_explanation(
                explainer=bad_explainer,
                model_input=np.zeros(FEATURE_COUNT),
                model_classes=MODEL_CLASSES,
                predicted_class="Normal",
                predict_probabilities=probabilities,
            )

    def test_lime_runs_for_current_model_input(self):
        row = np.zeros(FEATURE_COUNT, dtype=np.float64)
        row[0] = 0.25
        model = LimeTestModel()
        probabilities = lambda values: model.predict_proba(values)
        with patch.dict(
            os.environ,
            {
                "XAI_LIME_NUM_SAMPLES": "24",
                "XAI_LIME_BACKGROUND_SIZE": "8",
                "XAI_LIME_TOP_FEATURES": "3",
            },
        ):
            result = generate_lime_explanation(
                model_key="svm",
                model=model,
                model_input=row,
                model_classes=MODEL_CLASSES,
                scaler=FakeScaler(),
                predict_probabilities=probabilities,
                expected_prediction="Normal",
                expected_probabilities=probabilities(row.reshape(1, -1))[0],
            )
        self.assertTrue(result["available"])
        self.assertTrue(result["prediction_matches"])
        self.assertEqual(result["predicted_class"], "Normal")
        self.assertTrue(result["features"])


if __name__ == "__main__":
    unittest.main()
