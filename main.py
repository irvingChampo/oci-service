from fastapi import FastAPI, Depends, HTTPException, status
from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional
import os
import uvicorn

from data_access.db_client import DBClient
from models.consumption_predictor import ConsumptionPredictor
from optimizers.purchase_optimizer import PurchaseOptimizer
from config import settings # Importa la configuración

app = FastAPI(title="OCI Service", version="1.0.0", description="Microservicio para la optimización de compras e inventarios de cocinas comunitarias.")

# Inicializar clientes y modelos globalmente para que se carguen una sola vez
db_client = DBClient()
predictor = ConsumptionPredictor() # Esto cargará el modelo al iniciar la API
optimizer = PurchaseOptimizer()

# Pydantic models para validación de entrada y salida
class EventDetails(BaseModel):
    eventId: int = Field(..., description="ID único del evento para el cual se optimizarán las compras.")
    eventDate: str = Field(..., description="Fecha del evento en formato YYYY-MM-DD. Necesario para features temporales del modelo ML.")
    locationId: int = Field(..., description="ID de la locación (cocina) donde se realizará el evento.")
    expectedDiners: int = Field(..., gt=0, description="Número esperado de comensales. Usado para escalar las predicciones.")
    kitchenId: int = Field(..., description="ID de la cocina comunitaria organizadora del evento.")
    # Otros detalles del evento que tu modelo ML necesita como features
    eventType: str = Field(..., description="Tipo de evento (ej. 'Regular Service', 'Holiday Feast').")
    # Si tienes un campo para el coordinador, también podría ser una feature:
    # coordinatorId: Optional[int] = None

class PurchaseSuggestion(BaseModel):
    productId: int = Field(..., description="ID del producto sugerido para comprar.")
    productName: str = Field(..., description="Nombre del producto.")
    quantityToBuy: float = Field(..., gt=0, description="Cantidad sugerida a comprar del producto, en sus unidades base.")
    unit: str = Field(..., description="Unidad de medida del producto (ej. 'kg', 'litros', 'unidades').")
    estimatedUnitPrice: float = Field(..., ge=0, description="Precio unitario estimado del producto.")
    estimatedTotalCost: float = Field(..., ge=0, description="Costo total estimado para la cantidad sugerida de este producto.")

@app.post("/api/v1/oci/optimize-purchases", response_model=List[PurchaseSuggestion], summary="Optimizar lista de compras para un evento")
async def get_optimized_purchases(event_details: EventDetails):
    """
    Genera una lista de compras optimizada para un evento específico,
    considerando la demanda predicha, el inventario actual, las donaciones
    y el presupuesto disponible.
    """
    try:
        # 1. Obtener detalles completos del evento para el modelo ML
        # (El event_details que llega ya tiene lo básico, pero podríamos necesitar más de la DB)
        db_event_details = await db_client.get_event_details_for_prediction(event_details.eventId)
        if not db_event_details:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Event details not found in DB.")
        
        # Combinar los detalles de la request con los de la DB para el predictor
        full_event_details = {**db_event_details, **event_details.dict()}

        # 2. Predecir consumo de ingredientes
        predicted_consumption = predictor.predict_consumption(full_event_details)
        
        if not predicted_consumption:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No consumption predictions could be made for this event/products.")

        # 3. Obtener datos actuales (inventario, precios, donaciones, presupuesto)
        current_inventory = await db_client.get_current_inventory(event_details.locationId)
        product_prices = await db_client.get_product_prices(list(predicted_consumption.keys()))
        expected_donations = await db_client.get_expected_donations(event_details.eventId) # Actualmente es un stub vacío
        budget_limit = await db_client.get_event_budget(event_details.eventId)

        if budget_limit == 0:
            print(f"Warning: No budget found for event {event_details.eventId}. Proceeding with unlimited budget.")
            # Podrías establecer un límite por defecto alto o manejar este caso según la política.
            budget_limit = float('inf') # Sin límite de presupuesto si no se encuentra

        # 4. Optimizar compras
        optimized_list_raw = optimizer.optimize_purchases(
            predicted_consumption,
            current_inventory,
            product_prices,
            expected_donations,
            budget_limit
        )

        # 5. Formatear la respuesta
        response_list = []
        for prod_id, qty_to_buy in optimized_list_raw.items():
            if qty_to_buy > 0:
                product_info = await db_client.get_product_details(prod_id)
                if product_info:
                    price = product_prices.get(prod_id, 0.0) # Obtener precio para cálculo, 0.0 si no se encuentra
                    response_list.append(PurchaseSuggestion(
                        productId=prod_id,
                        productName=product_info.get("name", f"Producto ID {prod_id}"),
                        quantityToBuy=round(qty_to_buy, 2), # Redondear a 2 decimales para cantidades
                        unit=product_info.get("unit", "unidades"),
                        estimatedUnitPrice=round(price, 2),
                        estimatedTotalCost=round(qty_to_buy * price, 2)
                    ))
        
        if not response_list:
            # Si no se sugiere nada, podría ser que el inventario y las donaciones cubran todo
            # O que el presupuesto sea insuficiente.
            # Puedes personalizar este mensaje.
            return [] # No hay compras necesarias o posibles
            # raise HTTPException(status_code=status.HTTP_200_OK, detail="No purchases recommended. Inventory and donations might cover needs, or budget is insufficient.")

        return response_list

    except HTTPException: # Re-lanza HTTPExceptions ya definidas
        raise
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error de configuración del modelo: {e}. Asegúrate de que los archivos del modelo estén presentes."
        )
    except Exception as e:
        print(f"Unhandled error in optimize-purchases: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error interno del servidor al procesar la optimización de compras: {str(e)}"
        )

@app.get("/health", summary="Verificar el estado del microservicio OCI")
async def health_check():
    """
    Endpoint para verificar si el microservicio OCI está en funcionamiento.
    """
    return {"status": "ok", "service": "OCI"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)