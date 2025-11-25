from pulp import *
from typing import Dict, List, Any

class PurchaseOptimizer:
    def optimize_purchases(
        self,
        predicted_consumption: Dict[int, float], # {product_id: quantity_needed}
        current_inventory: Dict[int, float],    # {product_id: quantity_in_stock}
        product_prices: Dict[int, float],       # {product_id: unit_price}
        expected_donations: Dict[int, float],   # {product_id: quantity_donated} (placeholder)
        budget_limit: float                     # Presupuesto máximo disponible
    ) -> Dict[int, float]:
        """
        Calcula las cantidades óptimas de productos a comprar para satisfacer la demanda,
        considerando el inventario actual, donaciones esperadas y un presupuesto límite.
        """

        # 1. Definir el problema de optimización
        prob = LpProblem("Optimize Purchase", LpMinimize)

        # 2. Variables de decisión: cantidad a comprar de cada producto
        # Solo consideramos los productos que tienen una predicción de consumo
        product_ids = list(predicted_consumption.keys())
        purchase_vars = LpVariable.dicts("Buy", product_ids, 0, None, LpContinuous)

        # 3. Función objetivo: Minimizar el costo total de la compra
        prob += lpSum([purchase_vars[p_id] * product_prices.get(p_id, 0)
                       for p_id in product_ids if product_prices.get(p_id) is not None]), "Total Cost"

        # 4. Restricciones
        for p_id in product_ids:
            # Demanda a cubrir:
            # Lo que se tiene = inventario + donaciones esperadas + lo que se compra
            # Esto debe ser >= lo que se necesita
            
            # Cantidad que ya tenemos o esperamos tener sin comprar:
            available = current_inventory.get(p_id, 0.0) + expected_donations.get(p_id, 0.0)
            
            # Restricción: la suma de lo disponible y lo comprado debe cubrir la necesidad
            prob += available + purchase_vars[p_id] >= predicted_consumption[p_id], \
                    f"Demand_{p_id}"

        # Restricción de presupuesto: El costo total de la compra no debe exceder el presupuesto
        prob += lpSum([purchase_vars[p_id] * product_prices.get(p_id, 0)
                       for p_id in product_ids if product_prices.get(p_id) is not None]) <= budget_limit, \
                "Budget Limit"

        # Opcional: Podrías añadir otras restricciones, como:
        # - Cantidad mínima de compra por producto.
        # - Vida útil de productos perecederos (más complejo, podría necesitar una lógica externa al solver).
        # - Agrupar compras por proveedor.

        # 5. Resolver el problema
        prob.solve()

        # 6. Extraer y retornar resultados
        optimized_quantities: Dict[int, float] = {}
        if prob.status == LpStatusOptimal:
            print("Optimization successful!")
            for p_id in product_ids:
                # Solo añadir al resultado si la cantidad a comprar es significativa
                if purchase_vars[p_id].varValue is not None and purchase_vars[p_id].varValue > 0.001: # Evitar valores muy pequeños
                    optimized_quantities[p_id] = purchase_vars[p_id].varValue
        else:
            print(f"Optimization failed or not optimal: {LpStatus[prob.status]}")
            # En caso de fallo, podrías retornar un diccionario vacío o las necesidades brutas
            # para que el usuario decida manualmente.
            # Aquí, por simplicidad, retornaremos un diccionario vacío.
            return {}

        return optimized_quantities