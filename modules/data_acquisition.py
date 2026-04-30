"""
Data Acquisition Module

Downloads and prepares the UCI Human Activity Recognition (HAR) dataset for TDA analysis.
"""
import os
import zipfile
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(__file__), '../data')
URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip'
ZIP_PATH = os.path.join(DATA_DIR, 'UCI_HAR_Dataset.zip')
EXTRACTED_PATH = os.path.join(DATA_DIR, 'UCI HAR Dataset')


def download_and_extract():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(EXTRACTED_PATH):
        print('Downloading UCI HAR dataset...')
        urllib.request.urlretrieve(URL, ZIP_PATH)
        print('Extracting...')
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print('Done.')
        print(f'Dataset extracted to: {EXTRACTED_PATH}')
    else:
        print('UCI HAR dataset already exists.')
        print(f'Location: {EXTRACTED_PATH}')

if __name__ == '__main__':
    download_and_extract()
