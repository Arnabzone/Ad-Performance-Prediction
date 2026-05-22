# Digital Ad Performance Prediction

This project predicts how a digital ad campaign is likely to perform before launch. It uses historical Facebook ad campaign data from `data.csv` and predicts:

- CTR
- approved conversion rate
- a 0-100 ad performance score

## Project Structure

```text
.
├── app.py
├── data.csv
├── requirements.txt
├── models/
├── reports/
└── src/
    ├── data_preprocessing.py
    ├── predict.py
    └── train_model.py
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the Model

```bash
python -m src.train_model
```

This creates:

- `models/ad_performance_model.joblib`
- `reports/metrics.json`

## Predict From the Command Line

```bash
python -m src.predict --age 30-34 --gender M --interest1 20 --interest2 25 --interest3 22 --spent 10
```

## Run the Web App

```bash
streamlit run app.py
```

## Data Notes

The raw CSV has two layouts mixed together. In the later rows, campaign id columns are absent, which shifts values into the wrong columns when loaded directly. The preprocessing step repairs those rows before training so the model can use the full dataset.

The model uses audience and planned campaign inputs as features:

- `age`
- `gender`
- `interest1`, `interest2`, `interest3`
- `spent`

It avoids using `clicks`, `impressions`, and conversions as input features because those are post-launch outcomes.
