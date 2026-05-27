import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load dataset directly from URL
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies','Glucose','BloodPressure',
           'SkinThickness','Insulin','BMI',
           'DiabetesPedigree','Age','Outcome']

print("Loading dataset...")
df = pd.read_csv(url, names=columns)
print("Dataset loaded!")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nDisease cases: {df['Outcome'].value_counts()}")

# Preprocess
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train multiple models
models = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier(n_estimators=100),
    'SVM': SVC(),
    'XGBoost': XGBClassifier()
}

print("\n--- Model Results ---")
best_acc = 0
best_model = None
best_name = ""

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name}: {acc*100:.2f}%")
    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_name = name

print(f"\n✅ Best Model: {best_name}")
print(f"✅ Best Accuracy: {best_acc*100:.2f}%")

# Detailed report of best model
y_pred_best = best_model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - {best_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png')
plt.show()
print("Confusion matrix saved!")

# Save best model
joblib.dump(best_model, 'disease_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel saved!")
print(f"\n🏆 Final Accuracy: {best_acc*100:.2f}%")