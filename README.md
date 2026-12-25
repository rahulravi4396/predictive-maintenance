# Predictive Maintenance

End-to-end predictive maintenance system that uses machine sensor data to predict equipment failures before they happen.

Unplanned equipment failures cause downtime and costly repairs. This project uses historical sensor readings, such as temperature, vibration, torque, and tool wear, to predict whether a machine is likely to fail, so maintenance can be scheduled in advance.

## Workflow

- Data ingestion and cleaning
- Exploratory analysis and feature engineering
- Model training and evaluation, focusing on recall and F1 because failures are rare
- API deployment for predictions on new data

## Tech stack

Python, Pandas, scikit-learn, FastAPI, Docker, Docker Compose, pytest, and GitHub Actions.

## Train a model

1. Download the "AI4I 2020 Predictive Maintenance Dataset" from the UCI ML Repository.
2. Save the CSV as `data/ai4i2020.csv`.
3. Install dependencies and train:

   ```powershell
   python -m pip install -r requirements.txt
   python src/train.py
   ```

The best model is saved to `models/model.joblib`.

## Run the API

Using Docker Compose:

```powershell
docker compose up -d --build
```

Open:

- API: http://localhost:8000/
- Swagger UI: http://localhost:8000/docs

Stop the API:

```powershell
docker compose down
```

## Run tests

```powershell
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```
