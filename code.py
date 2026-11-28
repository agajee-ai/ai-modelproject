

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Training data
x = pd.DataFrame([[15, 50, 35, 20], [25, 35, 29, 20], [20, 70,80,100], [25, 60, 40, 30]], columns=["chm", "phy", "bio", "math"])

# Labels 
y = np.array(['fail','fail', "pass", 'pass' ])
# Create svm 
model = SVC()

# train model
model.fit(x, y)

# predict new data
prediction = model.predict([[2, 4, 6, 3], [35, 100 , 22,70]])
print(prediction)
#plt.scatter(x, y)

#plt.show()
