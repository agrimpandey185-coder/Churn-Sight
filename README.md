# ChurnSight

ChurnSight is an end-to-end machine learning system that predicts whether telecom customers are likely to leave.

## Project Structure

- `data/` — Stores raw, intermediate, and processed datasets.
- `notebooks/` — Contains exploratory analysis and experimentation notebooks.
- `src/` — Holds data preparation, model training, and prediction code.
- `src/data_prep.py` — Cleans and transforms data for machine learning.
- `src/train.py` — Trains and evaluates churn prediction models.
- `src/predict.py` — Loads trained artifacts and generates predictions.
- `api/` — Provides the prediction service through FastAPI.
- `api/main.py` — Defines API routes and application startup logic.
- `app/` — Hosts the Streamlit user dashboard.
- `app/dashboard.py` — Builds the interactive churn analysis interface.
- `models/` — Stores trained models and serialized preprocessing artifacts.
- `tests/` — Contains automated unit and integration tests.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Implementation steps and run instructions will be added as the project develops.

## Roadmap

- Prepare and validate the customer dataset
- Train and evaluate candidate churn models
- Expose predictions through FastAPI
- Build a Streamlit dashboard
- Add automated tests
