#  CAR PRICE PREDICTION PROJECT (with full cleaning steps)


# 1 Import Libraries
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report

# 2 Load Dataset
df = pd.read_csv("Car_Price_Data.csv", encoding='utf-8')
print(" Dataset Loaded Successfully!")
print("Initial Shape:", df.shape)


# 3 DATA CLEANING SECTION


# print("Length of year before cleaning year column" ,len(df["year"]) )


              #  YEAR COLUMN



# Convert to integer from string earlier it is object
df['year'] = pd.to_numeric(df['year'],errors='coerce')

df.dropna(subset=['year'], inplace=True)

# Convert to integer in case if any values are float
df['year'] = df['year'].astype(int)

print("Cleaned 'year' column")
print(df.info())

# print("Length of 'year' after cleaning:", len(df['year']))




#      PRICE COLUMN CLEANING


df['Price'] = df['Price'].astype(str)

# Remove commas
df['Price'] = df['Price'].str.replace(',', '')

# Convert to numeric
df['Price'] = pd.to_numeric(df['Price'], errors='coerce')

# Drop NaN rows
df.dropna(subset=['Price'], inplace=True)

# Convert to integer
df['Price'] = df['Price'].astype(int)

print("Cleaned 'Price' column successfully")
df.info()


# ----- kms_driven COLUMN CLEANING -----

# print(df['kms_driven'].unique())
# zero_kms_rows = df[df['kms_driven'] == 0]
# print(zero_kms_rows)

# Make a copy to avoid modifying original data unintentionally

df['kms_driven'] = (
    df['kms_driven']
    .astype(str)                     # ensure string for replace
    .str.replace(',', '')            # remove commas
    .str.replace('kms', '', case=False)  # remove 'kms' or 'KMS'
    .str.strip()                     # remove leading/trailing spaces
)

# Convert to numeric safely
df['kms_driven'] = pd.to_numeric(df['kms_driven'], errors='coerce')

# Remove invalid or zero values
df = df[df['kms_driven'].notna() & (df['kms_driven'] > 0)]

# Convert final column to integer
df['kms_driven'] = df['kms_driven'].astype(int)

print(" Cleaned 'kms_driven' column using pandas+numpy")



# # ----- FUEL_TYPE COLUMN CLEANING -----
#

df.dropna(subset = ['fuel_type'], inplace = True)





# # ----- company COLUMN CLEANING -----

# print(df["company"].unique())
# print(df.info())



# # ----- name COLUMN CLEANING -----


for i in df.index:
    company = df.loc[i, "company"]
    name = df.loc[i, "name"]
    name = name.replace(company + " ", "")
    name = ' '.join(name.split()[:3])
    df.loc[i, "name"] = name

# print(df["name"])
# print(len(df["name"]))
# print("--------",len(df["name"].unique())) o\p = 395
# print(df.info())

print(df.duplicated().value_counts())
df.drop_duplicates(inplace=True)
print(df.info())



# ----------- SAVE THE CLEANED DATASET FILE  ----------
df.to_csv('cleaned_data.csv', index=False)
