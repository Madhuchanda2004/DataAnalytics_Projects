import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv("heart_disease_dataset.csv")

print("Columns found in dataset:", df.columns.tolist())
print(df.head())

# =========================
# 2. Data Preprocessing
# =========================
# Encode Gender (Male=1, Female=0)
df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

# Split Blood Pressure into Systolic & Diastolic
bp_split = df["Blood Pressure"].str.split("/", expand=True)
df["Systolic"] = bp_split[0].astype(int)
df["Diastolic"] = bp_split[1].astype(int)

# Drop old BP column
df = df.drop(columns=["Blood Pressure"])

print("\nProcessed dataset sample:")
print(df.head())

# =========================
# 3. Features & Target
# =========================
X = df.drop(columns=["Heart Disease"])
y = df["Heart Disease"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# =========================
# 4. Train Model
# =========================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =========================
# 5. Evaluation
# =========================
y_pred = model.predict(X_test)

print("\nModel Evaluation Results")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# =========================
# 6. Confusion Matrix Plot
# =========================
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Disease", "Disease"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()
