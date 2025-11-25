import joblib
import os
import pandas as pd
from typing import Dict, Any, List
from datetime import datetime

class ConsumptionPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self._load_model_artifacts()
        self.product_ids_trained_on = [] # Mantener un registro de los IDs de producto para los que el modelo puede predecir

    def _load_model_artifacts(self):
        """
        Carga el modelo entrenado y el objeto de preprocesamiento.
        Estos archivos deben existir en la carpeta 'stored_models'.
        """
        model_path = os.path.join(os.path.dirname(__file__), '../stored_models/consumption_model.pkl')
        preprocessor_path = os.path.join(os.path.dirname(__file__), '../stored_models/preprocessor.pkl')
        product_ids_path = os.path.join(os.path.dirname(__file__), '../stored_models/product_ids.pkl')


        if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
            raise FileNotFoundError(
                f"Model artifacts not found. Expected at {model_path} and {preprocessor_path}. "
                "Please train the model externally and place the 'consumption_model.pkl' "
                "and 'preprocessor.pkl' files in the 'oci-service/stored_models/' directory."
            )
        try:
            self.model = joblib.load(model_path)
            self.preprocessor = joblib.load(preprocessor_path)
            self.product_ids_trained_on = joblib.load(product_ids_path) if os.path.exists(product_ids_path) else []

            print("ML Model and preprocessor loaded successfully.")
        except Exception as e:
            print(f"Error loading model artifacts: {e}")
            raise

    def _preprocess_input(self, event_details: Dict[str, Any]) -> pd.DataFrame:
        """
        Aplica las mismas transformaciones (Feature Engineering) que durante el entrenamiento.
        Este es un ejemplo, DEBES ADAPTARLO exactamente a cómo entrenaste tu modelo.
        """
        df = pd.DataFrame([event_details])

        # Ejemplo de Feature Engineering (ADAPTAR A TU MODELO)
        df['event_date'] = pd.to_datetime(df['event_date'])
        df['day_of_week'] = df['event_date'].dt.dayofweek
        df['month'] = df['event_date'].dt.month
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['is_holiday'] = 0 # Asumir no festivo a menos que tengas un lookup
        
        # Codificación de variables categóricas (ej. event_type, location_id, kitchen_id)
        # Esto DEBE hacerse con el mismo codificador que se usó en el entrenamiento.
        # Si usaste OneHotEncoder, el preprocessor debería contenerlo y aplicarlo aquí.
        # Por simplicidad, aquí se asume que las categóricas ya están numéricas o se manejan de otra forma.

        # Seleccionar y reordenar las características exactamente como las espera el modelo
        # Esto es crítico: las columnas deben ser las mismas y en el mismo orden.
        # El 'preprocessor' debería incluir la lógica para esto.
        
        # Para cada product_id que el modelo sabe predecir, creamos una entrada con las features del evento.
        # El modelo entrenado probablemente fue un MultiOutputRegressor o similar,
        # o un modelo que predice el consumo POR PRODUCTO dado las características del evento.
        # Aquí asumimos que nuestro modelo predice un consumo por porción/comida
        # y que se puede escalar por expected_diners

        features_for_each_product = []
        base_features = df[['day_of_week', 'month', 'is_weekend', 'is_holiday', 'expected_diners', 'location_id', 'kitchen_id', 'event_type']]
        
        for product_id in self.product_ids_trained_on:
            product_df = base_features.copy()
            product_df['product_id'] = product_id # Añadir el ID del producto como feature
            features_for_each_product.append(product_df)

        if not features_for_each_product:
            return pd.DataFrame()

        final_df_for_prediction = pd.concat(features_for_each_product, ignore_index=True)
        
        # Aplicar el preprocesador (escalado, codificación One-Hot, etc.)
        # El preprocesador DEBE manejar las columnas correctamente, incluyendo la adición/eliminación de columnas
        # que no se usaron en el entrenamiento.
        processed_df = self.preprocessor.transform(final_df_for_prediction)
        
        return processed_df

    def predict_consumption(self, event_details: Dict[str, Any]) -> Dict[int, float]:
        """
        Predice las cantidades de cada ingrediente necesarias para un evento.
        Retorna un diccionario {product_id: predicted_quantity_in_base_unit}.
        """
        if self.model is None or self.preprocessor is None:
            raise RuntimeError("Model or preprocessor not loaded.")

        # 1. Preprocesar los detalles del evento para el modelo ML
        processed_input = self._preprocess_input(event_details)
        
        if processed_input.empty:
            print("No product IDs found to predict for.")
            return {}

        # 2. Realizar la predicción
        predictions_array = self.model.predict(processed_input)
        
        # Convertir las predicciones a un diccionario {product_id: quantity}
        # Asumiendo que `processed_input` mantiene el orden de los product_id y que `predictions_array`
        # corresponde a este orden.
        predicted_quantities: Dict[int, float] = {}
        for i, product_id in enumerate(processed_input['product_id'].values):
            # Asegúrate de que las unidades de la predicción y las de la optimización coincidan.
            # Si tu modelo predice por porción, multiplica por expected_diners.
            # predictions_array[i] es la predicción para un product_id específico.
            predicted_quantities[int(product_id)] = float(predictions_array[i]) 
            
        return predicted_quantities