from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
import pandas as pd
import pyinputplus as pin 

data = {
   
    "age":[1, 2, 3, 4, 5, 6, 7, 8],
    "price":[8000000, 7000000, 6000000, 5000000, 4000000, 3000000, 2000000, 1000000],

}


df = pd.DataFrame(data)

x = df[["age"]]
y = df["price"]


x_train, x_test, y_train, y_test,= train_test_split(x,y, test_size=0.35, random_state=42)

model = KNeighborsClassifier(n_neighbors=5)
#model = LinearRegression()
#model = SMC()

model.fit(x_train,y_train)

prection= model.predict(pd.DataFrame({"age":[3]}))
print("prediction price", prection)
