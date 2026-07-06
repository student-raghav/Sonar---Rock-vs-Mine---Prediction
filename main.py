import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score 
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

sonar_data = pd.read_csv("sonar.csv", header = None )

sonar_data.head()
print(sonar_data.shape)
print(sonar_data.describe())
print(sonar_data[60].value_counts())

print("M ->Mine")
print("R->Rock")
print(sonar_data.groupby(60).mean())

# separating data and Labels
X = sonar_data.drop(columns = 60)
Y = sonar_data[60]

print(X)
print(Y)

# TRAING AND TEST DATA
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size =  0.1, stratify = Y, random_state = 1)
print(X.shape, X_train.shape, X_test.shape)
print(X_train)
print(Y_train)

#MODEL TRAINING --> LOGISTIC REGRESSION 
model = LogisticRegression()
#training the Logistuc Regression model with traing data
print(model.fit(X_train,Y_train))

#MODEL REGULATION
# accuracy on training data
X_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction,Y_train)

print("Accuracy on training data :" , training_data_accuracy)

#accuracy on test data
X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, Y_test)

print("Accuracy on test data: " ,test_data_accuracy)
#SVM
print("\n----- SUPPORT VECTOR MACHINE-----")
svm_model = SVC(kernel = 'linear')
svm_model.fit(X_train, Y_train)

X_train_prediction = svm_model.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
print("Training accuracy:" , training_data_accuracy)

X_test_prediction = svm_model.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction , Y_test)

print("Test Accuracy :", test_data_accuracy)

#RANDOM FOREST
print("\n ----- RANDOM FOREST -----")

rf_model = RandomForestClassifier(
    n_estimators = 100,
    random_state = 2
)
rf_model.fit(X_train, Y_train)
''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
X_train_prediction = rf_model.predict(X_train)''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
training_data_accuracy = accuracy_score(X_train_prediction , Y_train)

print("Training Accuracy :", training_data_accuracy)

X_test_prediction = rf_model.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction , Y_test)

print("Test Accuracy :" , test_data_accuracy)



#MAKING A PREDICTIVE SYSTEM

input_data = ()
# changing the input_data to a numpy array
input_data_as_numpy_array = np.asarray(input_data)
# reshape the np array as we are predicting for one instance
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)
prediction = model.predict(input_data_reshaped) 
print(prediction)

if(prediction[0] == 'R'):
    print('The object is a Rock')
else:
    print('The object is a mine') 


