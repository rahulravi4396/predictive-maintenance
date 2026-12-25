# Equipment Failure Predictor

## Step 1: train a model
1. Download "AI4I 2020 Predictive Maintenance Dataset" from the UCI ML Repository.
2. Save the CSV as `data/ai4i2020.csv`.
3. Run:

       pip install -r requirements.txt
       python src/train.py

The best model is saved to `models/model.joblib`.

## Next steps
- [ ] MLflow tracking
- [ ] FastAPI `/predict` endpoint (`app/`)
- [ ] Tests (`tests/`)
- [ ] Docker
- [ ] GitHub Actions
- [ ] AWS deployment
- [ ] Drift monitoring with Evidently
