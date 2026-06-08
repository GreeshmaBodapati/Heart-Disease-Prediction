
# HEART DISEASE PREDICTION PROJECT
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
# Scaling
from sklearn.preprocessing import StandardScaler
# Step1: Load Dataset
df = pd.read_csv("data/heart.csv")
print("Dataset Shape:", df.shape)
print(df.head())
# Step2:Preprocessing
X = df.drop("target", axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#Step3:Models
lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier(n_estimators=200, random_state=42)
svm = SVC(probability=True)
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
# Step4:Train Models
models = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "SVM": svm,
    "XGBoost": xgb
}
accuracies = []
print("\n=== Individual Model Accuracy ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    accuracies.append(acc)
    print(name, ":", round(acc, 4))
#Step5:Ensemble Model (Optimized)
ensemble = VotingClassifier(
    estimators=[
        ('rf', rf),
        ('xgb', xgb)
    ],
    voting='soft'
)
ensemble.fit(X_train, y_train)
ens_pred = ensemble.predict(X_test)
ens_acc = accuracy_score(y_test, ens_pred)
print("\n=== Ensemble Accuracy ===")
print("Ensemble:", round(ens_acc, 4))
#Step6:Evaluation
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, ens_pred))
print("\nClassification Report:")
print(classification_report(y_test, ens_pred))
#Step7:Graph
names = list(models.keys()) + ["Ensemble"]
accuracies.append(ens_acc)
plt.bar(names, accuracies)
plt.title("Model Comparison")
plt.ylabel("Accuracy")
plt.xticks(rotation=30)
plt.show()
import joblib
# Save the best model - change rf_model to your actual best model variable
joblib.dump(rf_model, 'models/model.pkl')
print("Model saved to models/model.pkl")
