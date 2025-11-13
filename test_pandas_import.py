import pandas as pd
import numpy as np

print("Pandas version:", pd.__version__)
print("NumPy version:", np.__version__)
print("Import successful!")

# Test reading the CSV file
try:
    books = pd.read_csv("books_cleaned.csv")
    print(f"CSV loaded successfully! Shape: {books.shape}")
except Exception as e:
    print(f"Error loading CSV: {e}")

