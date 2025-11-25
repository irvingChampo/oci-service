# Usa una imagen base de Python ligera
FROM python:3.9-slim-buster

# Establece el directorio de trabajo dentro del contenedor
WORKDIR /app

# Copia los archivos de requerimientos e instala las dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia los modelos entrenados y preprocesadores a la carpeta 'stored_models' en el contenedor
# Asegúrate de que estos archivos existan en tu host en la ruta oci-service/stored_models/
# y que se hayan generado mediante tu proceso de entrenamiento externo.
COPY stored_models/consumption_model.pkl ./models/stored_models/consumption_model.pkl
COPY stored_models/preprocessor.pkl ./models/stored_models/preprocessor.pkl
COPY stored_models/product_ids.pkl ./models/stored_models/product_ids.pkl
# Si usas product_ids.pkl

# Copia el resto del código de la aplicación
COPY . .

# Expone el puerto en el que correrá FastAPI
EXPOSE 8000

# Comando para iniciar la aplicación usando Gunicorn con Uvicorn workers para producción
# Es más robusto que solo uvicorn para un ambiente de producción.
CMD ["gunicorn", "main:app", "--workers", "4", "--worker-class", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000"]