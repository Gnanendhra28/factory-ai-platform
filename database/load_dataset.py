import pandas as pd
from sqlalchemy import create_engine


DATABASE_URL = "postgresql://gnanendhrajoy@localhost/smartfactory"

engine = create_engine(DATABASE_URL)


def load_dataset():

    query = """
    SELECT * FROM sensor_data;
    """

    df = pd.read_sql(query, engine)

    return df
