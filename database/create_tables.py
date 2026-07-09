from sqlalchemy import text

from database.connection import engine

with engine.begin() as conn:

    with open("database/schema.sql") as file:

        conn.execute(
            text(file.read())
        )

print("Tables Created")