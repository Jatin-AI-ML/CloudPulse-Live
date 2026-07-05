from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT_DIR / "cloud_dataset.csv"
ARTIFACT_DIR = ROOT_DIR / "artifacts"

TIMESTAMP_COL = "Timestamp"
LABEL_COL = "Anomaly_Label"
USER_COL = "User_ID"
WORKLOAD_COL = "Workload_Type"

NUMERIC_COLUMNS = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"]

RANDOM_STATE = 42
DEFAULT_TRAIN_FRAC = 0.7
DEFAULT_VAL_FRAC = 0.15

# Match observed anomaly prevalence (~8.7%) for Isolation Forest prior.
DEFAULT_IF_CONTAMINATION = 0.087
DEFAULT_IF_N_ESTIMATORS = 800
DEFAULT_LSTM_WINDOW = 30
DEFAULT_LSTM_THRESHOLD_QUANTILE = 0.99
DEFAULT_LSTM_LATENT_DIM = 64
DEFAULT_TRAIN_EPOCHS = 25
DEFAULT_TRAIN_BATCH_SIZE = 32
DEFAULT_CLF_N_ESTIMATORS = 500
BEST_MODEL_NAME = "supervised_classifier"
