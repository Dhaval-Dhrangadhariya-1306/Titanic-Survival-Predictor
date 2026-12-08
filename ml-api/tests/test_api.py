"""Automated tests for the Titanic Survival Prediction FastAPI backend."""

from pathlib import Path
import sys
import unittest

from fastapi.testclient import TestClient

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

import main  # noqa: E402


class TestTitanicAPI(unittest.TestCase):
    def setUp(self) -> None:
        loaded = main.load_trained_model()
        self.assertTrue(loaded, "Expected saved Titanic model to load cleanly.")
        self.client = TestClient(main.app)

    def test_root_endpoint(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["docs_url"], "/docs")
        self.assertEqual(data["health_url"], "/health")

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])

    def test_predict_survived_passenger(self) -> None:
        payload = {
            "pclass": 1,
            "sex": "female",
            "age": 29,
            "sibsp": 0,
            "parch": 0,
            "fare": 85.0,
            "embarked": "C",
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["prediction"], 1)
        self.assertEqual(data["result"], "Survived")
        self.assertIsInstance(data["survival_probability"], float)
        self.assertGreaterEqual(data["survival_probability"], 0.0)
        self.assertLessEqual(data["survival_probability"], 1.0)

    def test_predict_not_survived_passenger(self) -> None:
        payload = {
            "pclass": 3,
            "sex": "male",
            "age": 25,
            "sibsp": 0,
            "parch": 0,
            "fare": 7.25,
            "embarked": "S",
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["prediction"], 0)
        self.assertEqual(data["result"], "Did Not Survive")
        self.assertIsInstance(data["survival_probability"], float)

    def test_invalid_passenger_class(self) -> None:
        payload = {
            "pclass": 4,
            "sex": "male",
            "age": 30,
            "sibsp": 0,
            "parch": 0,
            "fare": 15.0,
            "embarked": "S",
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_invalid_gender(self) -> None:
        payload = {
            "pclass": 2,
            "sex": "unknown",
            "age": 30,
            "sibsp": 0,
            "parch": 0,
            "fare": 15.0,
            "embarked": "S",
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_negative_age(self) -> None:
        payload = {
            "pclass": 2,
            "sex": "female",
            "age": -5,
            "sibsp": 0,
            "parch": 0,
            "fare": 15.0,
            "embarked": "S",
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_negative_fare(self) -> None:
        payload = {
            "pclass": 2,
            "sex": "female",
            "age": 28,
            "sibsp": 0,
            "parch": 0,
            "fare": -12.5,
            "embarked": "S",
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_missing_required_fields(self) -> None:
        payload = {
            "pclass": 1,
            "sex": "female",
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_incorrect_data_types(self) -> None:
        payload = {
            "pclass": True,
            "sex": "female",
            "age": "twenty-five",
            "sibsp": "none",
            "parch": 0,
            "fare": 20.0,
            "embarked": "S",
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_cors_headers_for_allowed_origin(self) -> None:
        response = self.client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers.get("access-control-allow-origin"),
            "http://localhost:5173",
        )

    def test_model_loading_failure_handled_gracefully(self) -> None:
        missing_path = API_DIR / "models" / "does_not_exist.joblib"
        loaded = main.load_trained_model(missing_path)
        self.assertFalse(loaded)

        root_res = self.client.get("/")
        self.assertEqual(root_res.status_code, 200)
        self.assertFalse(root_res.json()["model_loaded"])

        health_res = self.client.get("/health")
        self.assertEqual(health_res.status_code, 503)

        predict_res = self.client.post(
            "/predict",
            json={
                "pclass": 3,
                "sex": "male",
                "age": 25,
                "sibsp": 0,
                "parch": 0,
                "fare": 7.25,
                "embarked": "S",
            },
        )
        self.assertEqual(predict_res.status_code, 503)

        # Restore model for any subsequent test
        self.assertTrue(main.load_trained_model())


if __name__ == "__main__":
    unittest.main()
