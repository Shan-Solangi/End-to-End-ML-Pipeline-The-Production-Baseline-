# Customer Churn ML Pipeline

Predicts which telecom customers are likely to leave, from raw CSV to a tested API.

- **Training:** scikit-learn pipelines compare Logistic Regression and Random Forest with 5-fold cross-validation
- **Tracking:** MLflow records the parameters, metrics and report for each model
- **Serving:** FastAPI validates each request and returns a churn probability
- **Delivery:** Docker image, plus automated tests on every push

## Results

Measured on a 20% test set (1,409 customers) that was not used for training or model selection.

| Model | Cross-validation ROC-AUC | Test ROC-AUC | Test accuracy |
|---|---|---|---|
| **Logistic Regression (selected)** | **0.846** | **0.841** | **80.6%** |
| Random Forest | 0.844 | 0.839 | 80.0% |

About 73% of customers in this data stay, so ROC-AUC is a better guide than accuracy alone.

## Quick start

```bash
git clone https://github.com/Shan-Solangi/End-to-End-ML-Pipeline-The-Production-Baseline-.git
cd End-to-End-ML-Pipeline-The-Production-Baseline-
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Run the API** with the included model, then open http://localhost:8000/docs

```bash
uvicorn app:app --reload
```

**Retrain and compare the runs** at http://localhost:5000

```bash
python train.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**Use Docker**

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

**Run the tests**

```bash
pytest
```

## API

`POST /predict` takes one customer. A full example is filled in at `/docs`. It returns:

```json
{ "churn": true, "churn_probability": 0.7672 }
```

`GET /health` returns `{"status": "ok"}`.

## Files

| File | Purpose |
|---|---|
| `train.py` | Prepares data, tunes both models, logs to MLflow and saves the best one |
| `app.py` | FastAPI service |
| `predict.py` | Quick check from the command line |
| `test_api.py` | API tests |
| `best_pipeline.joblib` | Saved preprocessing and model |
| `metrics.json` | Scores for the saved model |

Data: IBM Telco Customer Churn sample dataset (7,043 customers).

## Author

Shan Ali · [LinkedIn](https://www.linkedin.com/in/itxme-shan-ali) · shanalisolangipk@gmail.com
