from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
import joblib
import os

X, y = make_classification(n_samples=500, n_features=4, random_state=42)
model = LogisticRegression()
model.fit(X, y)

# os.makedirs("../../models", exist_ok=True)
ret = joblib.dump(model, "model.pkl")
print(f"Model saved to {ret}")

