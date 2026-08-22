# data/get_data.py
import pandas as pd
from sklearn.datasets import fetch_california_housing

def download_data():
    print("Fetching California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.to_csv("housing_data.csv", index=False)
    print("Saved to data/housing_data.csv successfully!")

if __name__ == "__main__":
    download_data()
