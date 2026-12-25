from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)

VALID_MACHINE = {
    "Type": "L",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500.0,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100.0,
}


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict():
    response = client.post("/predict", json=VALID_MACHINE)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["machine_failure"], bool)
    assert 0 <= body["failure_probability"] <= 1


def test_predict_rejects_missing_field():
    payload = VALID_MACHINE.copy()
    del payload["Torque [Nm]"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
