"""Fast API backend for testing a weather ML model."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OrdinalEncoder, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.utils import shuffle
from sklearn.base import TransformerMixin

app = FastAPI()

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"


outfit_mapping = {
    0: ("t-shirt", "shorts", "none"),
    1: ("t-shirt", "shorts", "hat"),
    2: ("t-shirt", "shorts", "beanie"),
    3: ("t-shirt", "pants", "none"),
    4: ("t-shirt", "pants", "hat"),
    5: ("t-shirt", "pants", "beanie"),
    6: ("long sleeve", "shorts", "none"),
    7: ("long sleeve", "shorts", "hat"),
    8: ("long sleeve", "shorts", "beanie"),
    9: ("long sleeve", "pants", "none"),
    10: ("long sleeve", "pants", "hat"),
    11: ("long sleeve", "pants", "beanie"),
    12: ("tank top", "shorts", "none"),
    13: ("tank top", "shorts", "hat"),
    14: ("tank top", "shorts", "beanie"),
    15: ("tank top", "pants", "none"),
    16: ("tank top", "pants", "hat"),
    17: ("tank top", "pants", "beanie"),
    18: ("hoodie", "shorts", "none"),
    19: ("hoodie", "shorts", "hat"),
    20: ("hoodie", "shorts", "beanie"),
    21: ("hoodie", "pants", "none"),
    22: ("hoodie", "pants", "hat"),
    23: ("hoodie", "pants", "beanie")
}

class Features(BaseModel):
    """Model input, matching the model's expected columns (temp in C)."""

    time: int
    temp_c: float
    dew_point_c: float
    rel_hum_pct: float
    wind_speed_kmh: float
    visibility_km: float
    press_kpa: float
    weather: str


def predict(features: Features) -> int:
    """Run the model and return its output code.

    TODO: replace the placeholder below with the real model call.

    Args:
        features: The model input.

    Returns:
        The integer code returned by the model.
    """
    loaded_model = joblib.load('model.joblib')
    preprocessor = joblib.load('preprocessor.joblib')

    model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", loaded_model)
    ])
    data = {
        "time" : features.time,
        "temp_c" : features.temp_c,
        "dew_point_c" : features.dew_point_c,
        "rel_hum_pct" : features.rel_hum_pct,
        "wind_speed_kmh" : features.wind_speed_kmh,
        "visibility_km" : features.visibility_km,
        "press_kpa" : features.press_kpa,
        "weather" : features.weather,
    }

    columns = [
        "Time", 
        "Temp_C", 
        "Dew Point Temp_C", 
        "Rel Hum_%", 
        "Wind Speed_km/h", 
        "Visibility_km", 
        "Press_kPa", 
        "Weather"
    ]

    data = [[
            features.time,
            features.temp_c,
            features.dew_point_c,
            features.rel_hum_pct,
            features.wind_speed_kmh,
            features.visibility_km,
            features.press_kpa,
            features.weather
        ]]



    x = pd.DataFrame(data, columns=columns)
    
    y_pred = model.predict(x)
    
    y = None
    print(y_pred)
    try:
        y = outfit_mapping.get(y_pred[0])
    except ValueError as e:
        pass

    # Placeholder until the model is available.
    
    return y


@app.post("/api/predict")
def predict_endpoint(features: Features) -> dict:
    """Predict endpoint for the frontend.

    Args:
        features: Request body with the model inputs (temp in C).

    Returns:
        A dict with the model's integer code.
    """
    code = predict(features)
    return {"code": code}


# Mount after the routes above so /api/* still works.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
