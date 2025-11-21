
# 1] Number of vehicles by company (Graphical)
# 2] Count number of vehicles per year (Graphical)
# 3] Count vehicles by fuel type (Graphical)
# 4] Company-wise Price Distribution (BoxPlot)
# 5] A] Crosstab using Company and Fuel_type
   # B] Crosstab using Group of price range and company
# 6] Calculate Q1 (25th percentile), Q3 (75th percentile) to get IQR(Inter Quartile Range)
# 7] Saving the final Data set after cleaning based on outliers


import warnings
import matplotlib.pyplot as plt
import pandas as pd
warnings.filterwarnings('ignore')

df = pd.read_csv('cleaned_data.csv')
df.info()


#Let's find
# 1] Number of vehicles by company

company_counts  = df['company'].value_counts()
# company_counts.plot(kind='bar')
fig, ax = plt.subplots()
# Add labels and title
plt.xlabel('Company Name')
plt.ylabel('Number of Records')
plt.title('Number of Records per Company')

# Plot bar chart
bars = ax.bar(company_counts.index, company_counts.values, color='skyblue')
ax.bar_label(bars)
plt.xticks(rotation=90)

# Display chart
# plt.show()


# 2] Count number of vehicles per year


year_counts = df['year'].value_counts().sort_index()  # sort_index() ensures ascending year order
# Create figure
fig, ax = plt.subplots(figsize=(8, 5))
# Plot bar chart
bars = ax.bar(year_counts.index, year_counts.values, color='lightgreen')
# Add value labels on bars
ax.bar_label(bars, padding=3)
# Add labels and title
plt.xlabel('Year')
plt.ylabel('Number of Vehicles')
plt.title('Yearwise Vehicle Count')
# Improve readability
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
# plt.show()

# 3] Count vehicles by fuel type
# 4] Company-wise Price Distribution(BoxPlot)
# 5] A] Crosstab using Company and Fuel_type
table = pd.crosstab(df['company'], df['fuel_type'], margins=True, margins_name='Total')
# print(table)


    # B] Crosstab using Group of price range and company
# Define bins (price ranges)
bins = [0, 500000, 1000000, 1500000, 2000000, 3000000, 5000000, 10000000]

# Define corresponding group names (labels)
labels = [
    '0 - 5 Lakh',
    '5 - 10 Lakh',
    '10 - 15 Lakh',
    '15 - 20 Lakh',
    '20 - 30 Lakh',
    '30 - 50 Lakh',
    '50 Lakh - 1 Cr'
]
# Add a new column 'group' in your DataFrame
df['group'] = pd.cut(df['Price'], bins=bins, labels=labels, right=True)
#%%
pd.crosstab(df['group'], df['company'])


#  6 ] Calculate Q1 (25th percentile), Q3 (75th percentile) to get IQR(Inter Quartile Range)
Q1 = df["Price"].quantile(0.25)
Q3 = df["Price"].quantile(0.75)
# print("Q1,Q3 values are ",Q1,",", Q3," respectively.")


# Compute Interquartile Range (IQR)
IQR = Q3 - Q1
# print("IQR value is ",IQR)

# Checking Lower and Upper bound to eliminate the unwanted vehicle based on price(to exclude outliers)
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
# print("Lower and upper values are ",lower,",", upper)


df_clean = df[(df["Price"] >= lower) & (df["Price"] <= upper)]
# print(df['Price'].max(),",",df['Price'].min())

df_clean.drop(columns = ['group'], inplace = True)


# 7] Saving the final Data set after cleaning based on outliers
df_clean.to_csv('finalCleanedDataset.csv', index=False)
df_clean.info()