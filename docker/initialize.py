
"""
FraudGuard deployment initialization.

Responsibilities:
1. Wait for MySQL.
2. Create application tables.
3. Verify and import the raw dataset if necessary.
4. Initialize the simulator checkpoint.
5. Verify the registered production model.
6. Train and register a model if no usable production model exists.
"""

import os
import time
from pathlib import Path

# Use a separate, persistent MLflow store for Docker deployment.
# The project directory is mounted at /app.
os.environ.setdefault(
    "MLFLOW_TRACKING_URI",
    "sqlite:////app/deployment_mlflow.db"
)

from src.database.database import (
    get_database_connection,
    create_tables,
    load_raw_transactions,
    initialize_simulator_checkpoint,
)


PROJECT_DIR = Path("/app")
DATASET_PATH = PROJECT_DIR / "data" / "raw" / "creditcard.csv"

MODEL_NAME = "fraud-detection-xgboost"
MODEL_ALIAS = "production"


def wait_for_database(max_attempts=30, delay_seconds=2):
    """Wait until the application database accepts connections."""

    print("Waiting for MySQL database...")

    for attempt in range(1, max_attempts + 1):
        connection = get_database_connection()

        if connection is not None:
            connection.close()
            print("MySQL connection established.")
            return True

        print(
            f"Database not ready. "
            f"Attempt {attempt}/{max_attempts}"
        )

        time.sleep(delay_seconds)

    raise RuntimeError(
        "MySQL did not become available within the allowed time."
    )


def get_dataset_row_count():
    """Count CSV data rows without loading the dataset into memory."""

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Required dataset not found: {DATASET_PATH}\n"
            "Place creditcard.csv in data/raw/."
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        total_lines = sum(1 for _ in file)

    # Subtract the CSV header.
    row_count = total_lines - 1

    if row_count <= 0:
        raise ValueError("The dataset is empty or has no data rows.")

    return row_count


def get_database_dataset_state():
    """Return the number of imported rows and highest source ID."""

    connection = get_database_connection()

    if connection is None:
        raise ConnectionError(
            "Could not connect to the application database."
        )

    cursor = None

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                COUNT(*),
                COALESCE(MAX(source_record_id), 0)
            FROM raw_transactions
            """
        )

        return cursor.fetchone()

    finally:
        if cursor:
            cursor.close()

        connection.close()


def ensure_dataset_imported():
    """
    Verify dataset completeness and reuse the existing loader
    when the import is incomplete.
    """

    expected_rows = get_dataset_row_count()

    current_rows, highest_source_id = get_database_dataset_state()

    print(f"Expected dataset rows: {expected_rows:,}")
    print(f"Database rows: {current_rows:,}")

    if current_rows > expected_rows:
        raise RuntimeError(
            "The database contains more rows than the supplied CSV. "
            "Check whether a different dataset was previously imported."
        )

    if (
        current_rows == expected_rows
        and highest_source_id == expected_rows
    ):
        print("Dataset is already completely imported.")
        return

    print("Dataset is missing or incomplete. Starting import...")

    if not load_raw_transactions():
        raise RuntimeError("Raw dataset import failed.")

    # Verify the import using database counts.
    imported_rows, highest_source_id = get_database_dataset_state()

    if (
        imported_rows != expected_rows
        or highest_source_id != expected_rows
    ):
        raise RuntimeError(
            "Dataset import verification failed. "
            f"Expected {expected_rows:,} rows, "
            f"found {imported_rows:,} rows, "
            f"highest source ID {highest_source_id:,}."
        )

    print(
        f"Dataset successfully verified: "
        f"{imported_rows:,} records."
    )


def ensure_production_model():
    """
    Load the current production model if available.
    Otherwise, train and register a replacement.
    """

    from mlflow.tracking import MlflowClient
    from src.mlflow_manager import MLflowManager

    client = MlflowClient()
    manager = MLflowManager(model_name=MODEL_NAME)

    print("Checking MLflow production model...")

    try:
        production_version = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=MODEL_ALIAS
        )

        print(
            f"Found production model version: "
            f"{production_version.version}"
        )

        # Check that the model artifacts can actually be loaded.
        manager.load_model(
            f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        )

        print("Existing production model is usable.")
        return

    except Exception as error:
        print(
            "No usable production model found. "
            f"Training will be required. Details: {error}"
        )

    from src.train import run_training

    print("Starting model training and registration...")

    run_training()

    # Verify that training assigned the production alias
    # and that the registered artifacts are accessible.
    production_version = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS
    )

    manager.load_model(
        f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    )

    print(
        "Production model successfully registered and verified. "
        f"Version: {production_version.version}"
    )


def main():
    print("=" * 60)
    print("FRAUDGUARD INITIALIZATION")
    print("=" * 60)

    # 1. Confirm dataset is available before initializing.
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset missing: {DATASET_PATH}"
        )

    # 2. Wait for MySQL.
    wait_for_database()

    # 3. Create database tables.
    print("\nPreparing database tables...")

    if not create_tables():
        raise RuntimeError("Database table initialization failed.")

    # 4. Verify and import the dataset.
    print("\nPreparing raw transaction dataset...")
    ensure_dataset_imported()

    # 5. Initialize simulator checkpoint.
    print("\nInitializing simulator checkpoint...")

    if not initialize_simulator_checkpoint():
        raise RuntimeError(
            "Simulator checkpoint initialization failed."
        )

    # 6. Ensure a usable production model exists.
    print("\nPreparing production model...")
    ensure_production_model()

    print("\n" + "=" * 60)
    print("FRAUDGUARD INITIALIZATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nINITIALIZATION FAILED: {error}")
        raise
