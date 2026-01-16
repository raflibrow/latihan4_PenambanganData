import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("Mental_Health_and_Social_Media_Balance_Dataset.csv")

df['High_Stress'] = df['Stress_Level(1-10)'].apply(lambda x: 1 if x > 5 else 0)

features = ['Age', 'Daily_Screen_Time(hrs)', 'Sleep_Quality(1-10)', 'Happiness_Index(1-10)']
X = df[features]
y = df['High_Stress']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))