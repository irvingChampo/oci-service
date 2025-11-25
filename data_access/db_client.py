import psycopg2
from psycopg2 import extras
from config import settings
from typing import Dict, List, Any, Optional

class DBClient:
    def __init__(self):
        self.conn_string = settings.DATABASE_URL
        self.conn = None

    def _get_connection(self):
        if self.conn is None or self.conn.closed:
            try:
                self.conn = psycopg2.connect(self.conn_string)
            except Exception as e:
                print(f"Error connecting to database: {e}")
                raise
        return self.conn

    async def get_current_inventory(self, location_id: int) -> Dict[int, float]:
        """
        Obtiene el inventario actual de productos para una locación específica.
        Retorna un diccionario {product_id: quantity}.
        """
        conn = self._get_connection()
        cur = conn.cursor(cursor_factory=extras.DictCursor)
        try:
            cur.execute(
                """
                SELECT product_id, quantity
                FROM Inventory
                WHERE location_id = %s;
                """,
                (location_id,)
            )
            inventory = {row['product_id']: float(row['quantity']) for row in cur.fetchall()}
            return inventory
        except Exception as e:
            print(f"Error fetching inventory for location {location_id}: {e}")
            raise
        finally:
            cur.close()

    async def get_product_prices(self, product_ids: List[int]) -> Dict[int, float]:
        """
        Obtiene los precios promedio recientes de productos.
        Retorna un diccionario {product_id: unit_price}.
        Podría ser más sofisticado (ej. el precio de la última compra).
        """
        conn = self._get_connection()
        cur = conn.cursor(cursor_factory=extras.DictCursor)
        try:
            # Selecciona el precio unitario de la compra más reciente para cada producto
            cur.execute(
                """
                SELECT DISTINCT ON (pi.product_id) pi.product_id, pi.unit_price
                FROM Purchase_Items pi
                JOIN Purchases p ON pi.purchase_id = p.id
                WHERE pi.product_id = ANY(%s)
                ORDER BY pi.product_id, p.purchase_date DESC;
                """,
                (product_ids,)
            )
            prices = {row['product_id']: float(row['unit_price']) for row in cur.fetchall()}
            return prices
        except Exception as e:
            print(f"Error fetching product prices: {e}")
            raise
        finally:
            cur.close()

    async def get_expected_donations(self, event_id: int) -> Dict[int, float]:
        """
        Obtiene las donaciones esperadas (o recientemente recibidas) que podrían
        aplicarse a un evento específico. Esta lógica puede ser compleja y depende
        de cómo gestiones las donaciones para eventos. Aquí es un placeholder.
        Retorna un diccionario {product_id: quantity}.
        """
        # Por simplicidad, se podría considerar que las donaciones no están vinculadas
        # directamente a un evento futuro específico en esta etapa,
        # sino que van al inventario general.
        # Si tienes una tabla Donation_Event_Link o similar, la usarías aquí.
        # Para este ejemplo, retornaremos un diccionario vacío.
        return {} # Placeholder

    async def get_event_budget(self, event_id: int) -> float:
        """
        Obtiene el presupuesto asignado para un evento específico.
        """
        conn = self._get_connection()
        cur = conn.cursor(cursor_factory=extras.DictCursor)
        try:
            cur.execute(
                """
                SELECT allocated_amount
                FROM Budgets
                WHERE event_id = %s
                ORDER BY period_end DESC -- Si hay múltiples presupuestos, toma el más reciente
                LIMIT 1;
                """,
                (event_id,)
            )
            result = cur.fetchone()
            return float(result['allocated_amount']) if result else 0.0
        except Exception as e:
            print(f"Error fetching event budget for event {event_id}: {e}")
            raise
        finally:
            cur.close()

    async def get_product_details(self, product_id: int) -> Optional[Dict[str, Any]]:
        """
        Obtiene los detalles de un producto (nombre, unidad) por su ID.
        """
        conn = self._get_connection()
        cur = conn.cursor(cursor_factory=extras.DictCursor)
        try:
            cur.execute(
                """
                SELECT name, unit
                FROM Products
                WHERE id = %s;
                """,
                (product_id,)
            )
            result = cur.fetchone()
            return dict(result) if result else None
        except Exception as e:
            print(f"Error fetching product details for product {product_id}: {e}")
            raise
        finally:
            cur.close()

    async def get_event_details_for_prediction(self, event_id: int) -> Optional[Dict[str, Any]]:
        """
        Obtiene los detalles de un evento necesarios para el preprocesamiento
        y la predicción del modelo de consumo.
        """
        conn = self._get_connection()
        cur = conn.cursor(cursor_factory=extras.DictCursor)
        try:
            cur.execute(
                """
                SELECT
                    e.event_date,
                    e.location_id,
                    e.expected_diners,
                    e.kitchen_id,
                    e.event_type,
                    -- Podrías añadir otras features aquí como weather_condition si la tuvieras
                    (SELECT COUNT(DISTINCT er.user_id) FROM Event_Registrations er WHERE er.event_id = e.id) as registered_volunteers_count
                FROM Events e
                WHERE e.id = %s;
                """,
                (event_id,)
            )
            result = cur.fetchone()
            return dict(result) if result else None
        except Exception as e:
            print(f"Error fetching event details for prediction for event {event_id}: {e}")
            raise
        finally:
            cur.close()