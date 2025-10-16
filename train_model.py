import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras import layers, models
import joblib

# ✅ Load dataset
df = pd.read_csv("iot_data.csv")

# ✅ Split features and labels
X = df.drop("label", axis=1)
y = df["label"]

# ✅ Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Standardize (scale) numeric features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ✅ Build deep learning model
model = models.Sequential([
    layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# ✅ Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ✅ Train the model
model.fit(X_train_scaled, y_train, epochs=30, batch_size=32, validation_split=0.2)

# ✅ Evaluate performance
loss, acc = model.evaluate(X_test_scaled, y_test)
print(f"\n✅ Test Accuracy: {acc:.2f}")

# ✅ Predictions for metrics
y_pred = (model.predict(X_test_scaled) > 0.5).astype(int)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ✅ Save model and scaler
model.save("iot_model.h5")
joblib.dump(scaler, "scaler.pkl")
print("\n✅ Model and scaler saved successfully!")
