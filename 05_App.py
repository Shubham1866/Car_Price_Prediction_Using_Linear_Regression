"""
Python Web Libraries/ Frameworks to create lightweight web app / framework
1 . Streamlit
2 . Flask
3 . Django
4 . FastAPI
"""

import streamlit as st
import pandas as pd
import pickle as pkl

st.title("Car Price Prediction App")
df = pd.read_csv("finalCleanedDataset.csv")
companies = sorted(df['company'].unique())
fuel_types = sorted(df['fuel_type'].unique())

company = st.selectbox("Select Company", companies)
names = sorted(df[df['company'] == company]['name'].unique())

name = st.selectbox("Select name", names)
year = st.number_input("Enter year", min_value=2000, max_value=2024, value=2015, step=1)
kms_driven = st.number_input("Enter kms driven", min_value=1000, max_value=4000000, value=50000, step=5000)
fuel_type = st.selectbox("Select fuel type", fuel_types)

if st.button("Predict Price"):
    myinput = pd.DataFrame(data = [[company, name, year, kms_driven, fuel_type]], columns = ['company', 'name', 'year', 'kms_driven', 'fuel_type'])
    st.write("Input Data:")
    st.dataframe(myinput)
    model = pkl.load(open('model.pkl', 'rb'))
    result = model.predict(myinput)
    st.success("Predicted price:" + str(round(result[0,0])))


# C:\Users\shubh\Data Science\Car Price Prediction Using Linear Regression>streamlit run 05_App.py