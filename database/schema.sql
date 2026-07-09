DROP TABLE IF EXISTS sensor_data;

CREATE TABLE sensor_data (

    "UDI" INTEGER PRIMARY KEY,

    "Product ID" VARCHAR(50),

    "Type" VARCHAR(5),

    "Air temperature [K]" DOUBLE PRECISION,

    "Process temperature [K]" DOUBLE PRECISION,

    "Rotational speed [rpm]" INTEGER,

    "Torque [Nm]" DOUBLE PRECISION,

    "Tool wear [min]" INTEGER,

    "Machine failure" INTEGER,

    "TWF" INTEGER,

    "HDF" INTEGER,

    "PWF" INTEGER,

    "OSF" INTEGER,

    "RNF" INTEGER,

    "Temperature Difference" DOUBLE PRECISION,

    "Power Estimate" DOUBLE PRECISION,

    "Wear Rate" DOUBLE PRECISION,

    "Temperature Stress" DOUBLE PRECISION,

    "Health Score" DOUBLE PRECISION
);