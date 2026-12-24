from fastapi.testclient import TestClient

from app import EXAMPLE, app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_probability():
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn"] == (body["churn_probability"] >= 0.5)


def test_loyal_customer_is_lower_risk():
    loyal = {**EXAMPLE, "tenure": 70, "Contract": "Two year", "TotalCharges": 6200.0}
    risky = client.post("/predict", json=EXAMPLE).json()["churn_probability"]
    safe = client.post("/predict", json=loyal).json()["churn_probability"]
    assert safe < risky


def test_rejects_bad_input():
    assert client.post("/predict", json={**EXAMPLE, "Contract": "Weekly"}).status_code == 422
    assert client.post("/predict", json={"gender": "Female"}).status_code == 422
