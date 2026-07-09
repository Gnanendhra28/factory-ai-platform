import pandas as pd

from database.connection import engine

query = """

SELECT *

FROM sensor_data

LIMIT 10;

"""

df = pd.read_sql(
    query,
    engine
)

print(df)