import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
iris = load_iris()
print(iris)
df = pd.DataFrame(iris.data, columns=iris.feature_names)
print(df)
print(df.head())
df["Flower"] = iris.target
print(df.head())
df["Flower"] = df["Flower"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})
print(df.head())
colors = {
    "Setosa": "red",
    "Versicolor": "green",
    "Virginica": "blue"
}
for flower in colors:
    data = df[df["Flower"] == flower]
    plt.scatter(
        data["sepal length (cm)"],
        data["petal length (cm)"],
        color=colors[flower],
        label=flower
    )

plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.title("Iris Flower Classification")
plt.legend()
plt.show()
from sklearn.model_selection import train_test_split
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier()

model.fit(X_train, y_train)
prediction = model.predict(X_test)

print(prediction)
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, prediction)

print("Accuracy:", accuracy)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, prediction)

print("\nConfusion Matrix")
print(cm)
from sklearn.metrics import classification_report

print("\nClassification Report")
print(classification_report(y_test, prediction, target_names=iris.target_names))
print("\nEnter Flower Measurements")

sl = float(input("Sepal Length: "))
sw = float(input("Sepal Width : "))
pl = float(input("Petal Length: "))
pw = float(input("Petal Width : "))

new_flower = [[sl, sw, pl, pw]]

prediction = model.predict(new_flower)

flower_name = iris.target_names[prediction[0]]

print("\nPredicted Flower:", flower_name)
