import pandas as pd
import pickle as pkl

company = input("Enter company name:")
name = input("Enter car name:")
year = int(input("Enter year:"))
kms_driven = int(input("Enter kms driven:"))
fuel_type = input("Enter fuel type:")

myinput = pd.DataFrame(data = [[company, name, year, kms_driven, fuel_type]], columns = ['company', 'name', 'year', 'kms_driven', 'fuel_type'])
model = pkl.load(open('model.pkl', 'rb'))

result = model.predict(myinput)
print("Predicted price:", round(result[0,0]))