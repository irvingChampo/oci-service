import os
from dotenv import load_dotenv

load_dotenv() # Carga las variables de entorno del archivo .env

class Settings:
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://user:password@host:port/dbname")
    # Agrega otras configuraciones si son necesarias, por ejemplo, JWT_SECRET si validas tokens aquí
    # JWT_SECRET: str = os.getenv("JWT_SECRET", "supersecretjwtkey")

settings = Settings()