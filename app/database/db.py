import os
from sqlalchemy import create_engine

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://touqeer@localhost/fraud_detection"
)

engine = create_engine(DATABASE_URL)