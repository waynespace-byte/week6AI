import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

# Simulate IoT sensor data (1000 samples)
np.random.seed(42)
data = pd.DataFrame({
    'soil_moisture': np.random.uniform(10, 50, 1000),  # %
    'temperature': np.random.uniform(15, 35, 1000),    # °C
    'humidity': np.random.uniform(40, 80, 1000),       # %
    'light_level': np.random.uniform(200, 1000, 1000), # lux
    'ph_level': np.random.uniform(5.5, 7.5, 1000),     # pH
    'yield': np.random.uniform(50, 200, 1000)          # kg/ha (target)
})

# Features and target
X = data.drop('yield', axis=1)
y = data['yield']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")

# Simulate prediction for new sensor data
new_data = pd.DataFrame({
    'soil_moisture': [30], 'temperature': [25], 'humidity': [60], 'light_level': [500], 'ph_level': [6.5]
})
predicted_yield = model.predict(new_data)
print(f"Predicted Yield: {predicted_yield[0]:.2f} kg/ha")

# Feature importance
print("Feature Importances:")
for feature, importance in zip(X.columns, model.feature_importances_):
    print(f"{feature}: {importance:.2f}")