from io import BytesIO
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from PIL import Image
import pytest

import api.main as api_main


def create_test_image_bytes(format_img: str = "JPEG") -> BytesIO:
    """Génère une petite image RGB en mémoire pour simuler un upload."""
    img = Image.new("RGB", (64, 64), color=(180, 120, 100))
    buf = BytesIO()
    img.save(buf, format=format_img)
    buf.seek(0)
    return buf


@pytest.fixture
def client(monkeypatch):
    """Client FastAPI avec modèles et prédictions simulés (sans fichiers .pth réels)."""
    monkeypatch.setenv("MODEL_BINARY_PATH", "/fake/binary.pth")
    monkeypatch.setenv("MODEL_MULTI_PATH", "/fake/multi.pth")

    # Simule le chargement des modèles dans lifespan
    monkeypatch.setattr(api_main, "load_multiclass_model", lambda **kwargs: MagicMock())

    # Simule la prédiction binaire conforme à BinaryclassResponse
    monkeypatch.setattr(
        api_main,
        "predict_binaryclass",
        lambda model, image, decision_threshold, device: {
            "prediction": "Bénin",
            "probability_malignant": 0.12,
            "probability_benign": 0.88,
            "medical_decision": "Seuil de confiance atteint, decision medicale possible",
            "decision_threshold": 0.65,
        },
    )

    # Simule la prédiction multiclasse conforme à MulticlasseResponse
    monkeypatch.setattr(
        api_main,
        "predict_multiclass",
        lambda model, image, class_names, decision_threshold, device: {
            "predicted_class": "NV",
            "predicted_class_index": 1,
            "confidence": 0.85,
            "probabilities": {
                "MEL": 0.05,
                "NV": 0.85,
                "BCC": 0.02,
                "AK": 0.01,
                "BKL": 0.04,
                "DF": 0.01,
                "VASC": 0.01,
                "SCC": 0.01,
            },
            "medical_decision": "Seuil de confiance atteint, decision medicale possible",
            "decision_threshold": 0.65,
        },
    )

    with TestClient(api_main.app) as test_client:
        yield test_client


def test_home_health_check(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "Online"


def test_predict_binary_valid_image(client):
    img_bytes = create_test_image_bytes("JPEG")
    response = client.post(
        "/predict/binaire",
        files={"file": ("lesion.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in ["Bénin", "Malin"]
    assert 0.0 <= data["probability_malignant"] <= 1.0
    assert 0.0 <= data["probability_benign"] <= 1.0


def test_predict_multi_valid_image(client):
    img_bytes = create_test_image_bytes("PNG")
    response = client.post(
        "/predict/multi",
        files={"file": ("lesion.png", img_bytes, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] == "NV"
    assert data["predicted_class_index"] == 1
    assert len(data["probabilities"]) == 8


@pytest.mark.parametrize("endpoint", ["/predict/binaire", "/predict/multi"])
def test_predict_rejects_non_image_file(client, endpoint):
    fake_txt = BytesIO(b"ceci n est pas une image")
    response = client.post(
        endpoint,
        files={"file": ("document.txt", fake_txt, "text/plain")},
    )
    assert response.status_code == 400
    assert "image valide" in response.json()["detail"]
