# Fasal Mitra: Crop Recommendation Backend

Flask API that recommends crops from soil and weather values, using a scikit-learn Random Forest classifier. It is the crop recommendation backend for **Fasal Mitra**, a crop advisory app for Indian farmers. This repository contains only the backend and model training code.

## Files

| File | Purpose |
|------|---------|
| `app.py` | Flask API |
| `trainmodel.py` | Trains the model and saves `crop_model.pkl` |
| `Crop_recommendation.csv` | Training data |
| `crop_model.pkl` | Trained model |

## Getting started

```bash
git clone https://github.com/Udaytinker26/crop-recommendation-backend.git
cd crop-recommendation-backend

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python app.py                   # http://localhost:10000
```

Set the `PORT` environment variable to use a different port.

To retrain the model:

```bash
pip install pandas
python trainmodel.py
```

## API

`GET /` returns a status message.

`POST /predict` takes JSON:

```json
{"N": 90, "P": 42, "K": 43, "temperature": 20.8, "humidity": 82, "ph": 6.5, "rainfall": 202.9}
```

It returns a `recommendations` list sorted by confidence (percent). Each item has `crop`, `confidence` and `level`. Crops with at least 10% confidence are listed; if none reach it, only the top crop is returned.

## Model

Random Forest with 200 trees, trained on 80% of the data. The other 20% is held out.

## Limitations

Recommendations may be wrong for a particular field, season or region. Check with a local agriculture expert before making farming decisions.

## Contributing

Issues and pull requests are welcome.
