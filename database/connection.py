from sqlalchemy import create_engine

DATABASE_URL = (
    "postgresql://localhost/smartfactory"
)

engine = create_engine(
    DATABASE_URL
)