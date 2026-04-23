import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load data
df = pd.read_csv("Churn_Modelling.csv")

# Preprocessing
df.drop(columns=['RowNumber','CustomerId','Surname'], inplace=True)
df = pd.get_dummies(df, columns=['Geography','Gender'], drop_first=True)

X = df.drop(columns=['Exited'])
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=43)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Save scaler
with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Model
model = Sequential([
    Dense(32, activation='relu', input_dim=11),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

model.fit(X_train_scaled, y_train, epochs=100, validation_split=0.2)

# Save model
model.save("model/churn_model.h5")

print("✅ Model & scaler saved!")