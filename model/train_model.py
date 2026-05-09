import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load data
df = pd.read_csv('dataset/interview_data.csv')
print("✅ Dataset loaded! Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("Target distribution:\n", df['selected'].value_counts())

# Clean
df.drop_duplicates(inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)

# Features & Target
X = df.drop('selected', axis=1)
y = df['selected']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Train models
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42)
}

best_model = None
best_accuracy = 0

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{name}: Accuracy = {acc:.4f}")
    print(classification_report(y_test, y_pred))
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name

print(f"\n🏆 Best Model: {best_model_name} — Accuracy: {best_accuracy:.4f}")

# Save
joblib.dump(best_model, 'model.pkl')
joblib.dump(scaler,     'scaler.pkl')
print("✅ model.pkl saved!")
print("✅ scaler.pkl saved!")

# cd "C:\Users\Sharath sharu\OneDrive\Desktop\Mr.Sharath\BUG BUSTER"
# git init
# git config --global user.name "YourName"
# git config --global user.email "youremail@gmail.com"
# git add .
# git commit -m "ML model complete - Member 3"
# git remote add origin https://github.com/YOURUSERNAME/BUG-BUSTER.git
# git branch -M main
# git push -u origin main