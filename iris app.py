import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Load iris data
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Series(iris.target).map(dict(enumerate(iris.target_names)))

# Train model
X = df[iris.feature_names]
y = df['species']
model = RandomForestClassifier()
model.fit(X, y)

# Streamlit UI
st.title("🌸 Iris Flower Species Classifier")
st.write("Enter the flower measurements below:")

# Inputs from user
sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Predict
sample = [[sepal_length, sepal_width, petal_length, petal_width]]
prediction = model.predict(sample)[0]

st.subheader("Prediction:")
st.success(f"The predicted species is: **{prediction}**")
