"""Column names, valid ranges and settings shared by training and the API."""

# Original AI4I 2020 column names, mapped to short snake_case names.
# (XGBoost and LightGBM reject feature names containing [ ] or <.)
RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

TARGET = "machine_failure"

# Columns that must never be model inputs.
# - udi / product_id are identifiers, not measurements.
# - The five failure-mode flags describe HOW the machine failed. They are only known
#   after a failure, and machine_failure is (almost) their OR, so using them would leak
#   the answer into the inputs.
ID_COLUMNS = ["udi", "product_id"]
FAILURE_MODE_COLUMNS = ["twf", "hdf", "pwf", "osf", "rnf"]

CATEGORICAL = ["type"]
TYPES = ["L", "M", "H"]  # low / medium / high product quality variant
NUMERIC_RAW = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
# Features computed from the raw readings (see pm/features.py).
NUMERIC_ENGINEERED = ["temp_diff_k", "power_w", "strain_nm_min"]

# Physically plausible ranges, used to reject broken rows on load and bad API input.
# These are deliberately wider than the training data; the API separately flags
# inputs that fall outside the range the model was trained on.
PLAUSIBLE_RANGES = {
    "air_temp_k": (250.0, 350.0),
    "process_temp_k": (250.0, 360.0),
    "rotational_speed_rpm": (0.0, 5000.0),
    "torque_nm": (0.0, 200.0),
    "tool_wear_min": (0.0, 500.0),
}

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
DATA_FILE = "ai4i2020.csv"

RANDOM_SEED = 42
