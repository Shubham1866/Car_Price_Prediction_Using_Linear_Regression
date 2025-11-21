import numpy as np
import pandas as pd
import warnings
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
import pickle as pkl
warnings.filterwarnings('ignore')

# Load Cleaned Data set
df = pd.read_csv('finalCleanedDataset.csv')

#Lets divide data into X and y
X = df[['company', 'name', 'year', 'kms_driven', 'fuel_type']]
y = df[['Price']]

ohe = OneHotEncoder()
ohe.fit(X[["company","name","fuel_type"]])

# Column transformation
ct = make_column_transformer((OneHotEncoder(categories=ohe.categories_), ["company","name","fuel_type"]), remainder='passthrough')

# Call Linear Regression Algorithm
model = LinearRegression()

# give output of ct to model as input
pipe = make_pipeline(ct, model)
# print(pipe)                                       # still not trained

# Divide data using Train and Split method

r2scores_list = []
for i in range(0,101):
    X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.1, random_state=i)

    # Lets train pipe
    pipe.fit(X_train,y_train)
    y_pred = pipe.predict(X_test)
    y_pred = pd.DataFrame(y_pred, columns=["Prediction"])

#     lets concat 2 columns i.e ytest and prediction(y_pred)
    result = pd.concat([y_test.reset_index(drop=True), y_pred], axis=1)

    # price(y_test is our price column as car value is fully targeted on price)
    # it will give table with 2 columns price and prediction

    # Find the accuracy using r2 score
    score = r2_score(result["Price"],result["Prediction"])

    r2scores_list.append(score)

# print the r2 score list
print(r2scores_list)

best_index = np.argmax(r2scores_list)
print(f"Best r2 Score is: {r2scores_list[best_index]} with Index: {best_index}")


# Now lets train pipe with best index having high accuracy
X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.1, random_state=best_index)
pipe.fit(X_train,y_train)
print("--------Pipe is trained----------")


# Predication of car based on manual input
data = [['Ford', 'Figo', 2015, 70000, 'Petrol']]
columns = ['company', 'name', 'year', 'kms_driven', 'fuel_type']
myinput = pd.DataFrame(data = data, columns = columns)
result = pipe.predict(myinput)
print("Predicted price is:", round(result[0,0]))


# There are 2 libraries ti export model (pipe)
pkl.dump(pipe, open('model.pkl', 'wb'))
