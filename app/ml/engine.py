import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from keras.models import Model, load_model
from keras.layers import Input, Dense, Dropout
from keras.callbacks import EarlyStopping
import joblib
import os
import logging

logger = logging.getLogger(__name__)

class AnomalyDetector:
    def __init__(self, model_path="app/ml/models"):
        self.model_path = model_path
        os.makedirs(model_path, exist_ok=True)
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(contamination=0.01, random_state=42)
        self.dbscan = DBSCAN(eps=2, min_samples=5)
        self.autoencoder = None
        self.is_fitted = False
        
        # Load models if they exist
        self.load_models()

    def build_autoencoder(self, input_dim):
        input_layer = Input(shape=(input_dim,))
        encoder = Dense(64, activation="relu")(input_layer)
        encoder = Dropout(0.1)(encoder)
        encoder = Dense(32, activation="relu")(encoder)
        
        decoder = Dense(64, activation="relu")(encoder)
        decoder = Dropout(0.1)(decoder)
        decoder = Dense(input_dim, activation=None)(decoder)
        
        return Model(inputs=input_layer, outputs=decoder)

    def train(self, df: pd.DataFrame):
        """Train all models using the provided DataFrame"""
        try:
            # Preprocessing
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                logger.warning("No numeric data to train on")
                return

            # Fill missing values
            df = df.ffill().fillna(0)
            
            # Fit Scaler
            X = self.scaler.fit_transform(df[numeric_cols])
            
            # 1. Isolation Forest
            self.iso_forest.fit(X)
            
            # 2. DBSCAN (Lazy fit, actually doesn't store state for new points easily in sklearn implementation without re-fitting or using specialized methods, but we'll re-fit/predict for batch analysis)
            # For streaming, DBSCAN is hard. We might skip it for stream prediction or use it only for batch analysis.
            
            # 3. Autoencoder
            input_dim = X.shape[1]
            self.autoencoder = self.build_autoencoder(input_dim)
            self.autoencoder.compile(optimizer='adam', loss='mse')
            self.autoencoder.fit(X, X, epochs=50, batch_size=32, verbose=0, callbacks=[EarlyStopping(monitor='loss', patience=5)])
            
            self.is_fitted = True
            self.save_models()
            logger.info("Models trained and saved successfully.")
            
        except Exception as e:
            logger.error(f"Error during training: {e}")

    def predict(self, data: dict) -> dict:
        """
        Predict anomalies for a single data point (dictionary).
        Returns dictionary with anomaly scores/flags.
        """
        if not self.is_fitted:
            return {"status": "not_fitted"}

        try:
            # Convert dict to DataFrame (single row)
            df = pd.DataFrame([data])
            # Select numeric columns that match training (assuming consistent schema)
            # In a real app, ensure column alignment
            
            # Basic safe-guard: clean inputs
            df = df.fillna(0) # Simplify
            
            # Transform
            # Note: This requires the exact same columns as training. 
            # Ideally we keep a list of feature names.
            # For now, assuming direct mapping. 
            X = self.scaler.transform(df)

            # 1. Isolation Forest
            iso_pred = self.iso_forest.predict(X)[0] # -1 for anomaly
            iso_anomaly = (iso_pred == -1)

            # 2. Autoencoder
            reconstruction = self.autoencoder.predict(X, verbose=0)
            mse = np.mean(np.power(X - reconstruction, 2), axis=1)[0]
            # Threshold needs to be defined from training. For now hardcode or dynamic?
            # Let's say if mse > 0.5 (arbitrary for prototype, needs calibration)
            auto_anomaly = (mse > 1.0) 

            return {
                "isolation_forest": bool(iso_anomaly),
                "autoencoder_mse": float(mse),
                "autoencoder_anomaly": bool(auto_anomaly),
                "combined_alert": bool(iso_anomaly or auto_anomaly)
            }

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {"error": str(e)}

    def save_models(self):
        joblib.dump(self.scaler, os.path.join(self.model_path, "scaler.pkl"))
        joblib.dump(self.iso_forest, os.path.join(self.model_path, "iso_forest.pkl"))
        if self.autoencoder:
            self.autoencoder.save(os.path.join(self.model_path, "autoencoder.keras"))

    def load_models(self):
        try:
            scaler_path = os.path.join(self.model_path, "scaler.pkl")
            iso_path = os.path.join(self.model_path, "iso_forest.pkl")
            auto_path = os.path.join(self.model_path, "autoencoder.keras")
            
            if os.path.exists(scaler_path) and os.path.exists(iso_path):
                self.scaler = joblib.load(scaler_path)
                self.iso_forest = joblib.load(iso_path)
                if os.path.exists(auto_path):
                    self.autoencoder = load_model(auto_path)
                self.is_fitted = True
                logger.info("Models loaded from disk.")
        except Exception as e:
            logger.warning(f"Could not load models: {e}")

detector = AnomalyDetector()

def train_model_from_db():
    from app.db.database import engine
    
    query = "SELECT * FROM sensor_data"
    try:
        df = pd.read_sql(query, engine)
        if not df.empty:
            # Drop non-numeric for training if needed, or handle in train
            # Currently train() uses select_dtypes, so passing full DF is fine.
            logger.info(f"Training on {len(df)} records from DB...")
            detector.train(df)
            return True, f"Trained on {len(df)} records"
        else:
            return False, "Database is empty"
    except Exception as e:
        logger.error(f"DB Training error: {e}")
        return False, str(e)
