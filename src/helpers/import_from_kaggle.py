import os
import pandas as pd
from dotenv import load_dotenv
from kaggle.api.kaggle_api_extended import KaggleApi
from pathlib import Path

KAGGLE_DATASET = "sahistapatel96/bankadditionalfullcsv"
DATA_RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

load_dotenv()

def _get_api():
    api = KaggleApi()
    api.set_config_value("username", os.getenv("KAGGLE_USERNAME"), quiet=True)
    api.set_config_value("key", os.getenv("KAGGLE_API_TOKEN"), quiet=True)
    return api


def load_data(dataset: str = KAGGLE_DATASET):
    csv_path = DATA_RAW_DIR / "bank-additional-full.csv"

    if not csv_path.exists():
        api = _get_api()
        api.dataset_download_files(dataset, path=str(DATA_RAW_DIR), unzip=True)
        print(f"Downloaded to {DATA_RAW_DIR}")

    return pd.read_csv(csv_path, sep=";")