import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_preprocessing import load_data, clean_data
from src.train_model import train
from src.evaluate import evaluate_model
from src.utils import save_model

# Load data
df = load_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Clean data
df = clean_data(df)

# Split
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train
model = train(X_train, y_train)

# Evaluate
acc, report, y_pred = evaluate_model(model, X_test, y_test)

print("Accuracy:", acc)
print(report)

# Save model
save_model(model, "models/model.pkl")

# Save predictions
pred_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

pred_df.to_csv("outputs/predictions.csv", index=False)

print("Pipeline executed successfully!")