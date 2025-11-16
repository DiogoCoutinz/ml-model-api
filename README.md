# Meta Ads Lead Predictor API

API para prever leads de adsets do Meta Ads usando XGBoost.

## 🚀 Endpoint

### POST `/predict`

Prediz número de leads para um adset.

**Request:**
```json
{
  "data": {
    "adset_cpl": 5.2,
    "campaign_cpl": 4.1,
    "campaign_leads": 3,
    "adset_ctr": 1.9,
    "adset_cpc": 0.25,
    "adset_spend": 12.5
  }
}
```

**Response:**
```json
{
  "predicted_leads": 2.27,
  "status": "success"
}
```

## 📊 Model Info

- **Algorithm:** XGBoost Regressor
- **Features:** 88 engineered features
- **Performance:** R² = 0.929, MAE = 0.21

## 🛠️ Tech Stack

- FastAPI
- XGBoost
- Pandas/NumPy
- Docker

