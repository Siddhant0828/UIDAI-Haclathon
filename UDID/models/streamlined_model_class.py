import pandas as pd
import numpy as np

class StreamlinedMigrationModel:
    def __init__(self, forecast_model, class_model, scaler, imputer, feature_names):
        self.forecast_model = forecast_model
        self.class_model = class_model
        self.scaler = scaler
        self.imputer = imputer
        self.feature_names = feature_names

    def _preprocess(self, X: pd.DataFrame):
        X = X[self.feature_names].astype(np.float64)
        X = X.replace([np.inf, -np.inf], np.nan)
        X_clean = self.imputer.transform(X)
        return self.scaler.transform(X_clean)

    def predict(self, X: pd.DataFrame):
        X_scaled = self._preprocess(X)

        forecast = self.forecast_model.predict(X_scaled)
        class_pred = self.class_model.predict(X_scaled)
        class_proba = self.class_model.predict_proba(X_scaled)

        return {
            "enrolment_forecast": forecast.tolist(),
            "migration_pressure": class_pred.tolist(),
            "pressure_probability": class_proba[:, 1].tolist()
        }

    def predict_single(self, data: dict):
        return self.predict(pd.DataFrame([data]))
