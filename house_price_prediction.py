from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# 1. Load Data
base_dir = Path(__file__).resolve().parent
csv_path = base_dir / "train.csv"
if not csv_path.exists():
    raise FileNotFoundError(f"Could not find dataset at {csv_path}")

df = pd.read_csv(csv_path)

# 2. Data Preprocessing & Feature Selection
# Selecting key numerical features to predict the target variable (SalePrice)
features = ['LotArea', 'OverallQual', 'YearBuilt', 'TotalBsmtSF', 'GrLivArea']
df = df.dropna(subset=features + ['SalePrice'])

X = df[features]
y = df['SalePrice']

# 3. Train/Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model Training (Random Forest)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluation
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f"Model Root Mean Squared Error (RMSE): ${rmse:,.2f}")

# 6. Feature Importance Visualization
importance = model.feature_importances_
plt.figure(figsize=(8, 5))
pd.Series(importance, index=features).sort_values().plot(kind='barh', color='teal')
plt.title('Feature Importance in Predicting House Prices')
plt.xlabel('Relative Importance')
output_path = base_dir / 'Feature_Importance.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved feature importance chart to {output_path}")