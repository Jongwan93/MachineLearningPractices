#SVR

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score

dataset = pd.read_csv('data/Data.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values
y = y.reshape(len(y),1)         # reshape y into 2D array for scaling

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

# feature scaling. X and Y both need to be done
sc_X = StandardScaler()
sc_y = StandardScaler()
# scale both X and Y
X_train = sc_X.fit_transform(X_train)
y_train = sc_y.fit_transform(y_train)

# train SVR model with RBF kernel
regressor = SVR(kernel = 'rbf')
# maybe use ravel()? regressor.fit(X_train, y_train.ravel())
regressor.fit(X_train, y_train)

# Predict on test set and inverse-transform y_pred back to original scale.
# so people can understand
y_pred = sc_y.inverse_transform(regressor.predict(sc_X.transform(X_test)).reshape(-1,1))
np.set_printoptions(precision=2)
print(np.concatenate((y_pred.reshape(len(y_pred),1), y_test.reshape(len(y_test),1)),1))

print(r2_score(y_test, y_pred))