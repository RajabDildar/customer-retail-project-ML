import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("customer_retail.csv")

print(df.head())

df = df.dropna()

df = df[['Quantity','UnitPrice','Country']]

encoder = LabelEncoder()
df['Country_encoded'] = encoder.fit_transform(df['Country'])

plt.figure(figsize=(8,5))
plt.scatter(df['Quantity'], df['UnitPrice'])
plt.xlabel('Quantity')
plt.ylabel('UnitPrice')
plt.title('Scatter Plot of Quantity vs UnitPrice')
# plt.colorbar(label='Country')
plt.show()

x=df[['Quantity','UnitPrice']]
y=df['Country_encoded']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

# Logistic Regression
print("Logistic Regression")
log_model = LogisticRegression()
log_model.fit(x_train, y_train)
y_pred = log_model.predict(x_test)
log_accuracy = accuracy_score(y_test, y_pred)
print("Logistic Regression Accuracy:", log_accuracy)
cm_log = confusion_matrix(y_test, y_pred)
print("Confusion Matrix for Logistic Regression:\n", cm_log)

# Decision tree
print("Decision Tree")
dt_model = DecisionTreeClassifier()
dt_model.fit(x_train, y_train)
y_pred = dt_model.predict(x_test)
dt_accuracy = accuracy_score(y_test, y_pred)
print("Decision Tree Accuracy:", dt_accuracy)
cm_dt = confusion_matrix(y_test, y_pred)
print("Confusion Matrix for Decision Tree:\n", cm_dt)

# KNN
print("KNN")
knn_model = KNeighborsClassifier()
knn_model.fit(x_train, y_train)
y_pred = knn_model.predict(x_test)
knn_accuracy = accuracy_score(y_test, y_pred)
print("KNN Accuracy:", knn_accuracy)
cm_knn = confusion_matrix(y_test, y_pred)
print("Confusion Matrix for KNN:\n", cm_knn)

# difference of all models using bar chart
models = ['Logistic Regression', 'Decision Tree', 'KNN']
accuracies = [log_accuracy, dt_accuracy, knn_accuracy]
plt.figure(figsize=(8,5))
plt.bar(models, accuracies)
plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.title('Comparison of Models')
plt.show()
