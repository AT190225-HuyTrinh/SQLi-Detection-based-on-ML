import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
data = pd.read_csv("SQL_Dataset.csv")

x = data['Query']
y = data['Label']

tfidf = TfidfVectorizer(max_features=5000, lowercase=True, analyzer='word', token_pattern=r"(?u)\b[^\s]+\b", ngram_range=(1, 2))
x_vector = tfidf.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_vector, y, test_size = 0.2, random_state = 42)
rt_model = RandomForestClassifier()
rt_model.fit(x_train, y_train)
y_predict = rt_model.predict(x_test)

accuracy = accuracy_score(y_test, y_predict)
confus_matrix = confusion_matrix(y_test, y_predict)
class_report = classification_report(y_test, y_predict)
print("================Random Forest Model Assessment================\n")
print(f"Accuracy: {accuracy: .4f}")
print("\nConfusion Matrix: \n", confus_matrix)
print("\nClassification Report: \n", class_report)
MODEL_FILENAME = 'rt_model.joblib'
VECTORIZER_FILENAME = 'tfidf_rt.joblib'
joblib.dump(rt_model, MODEL_FILENAME)
print(f"\nĐã lưu mô hình Random Tree thành: {MODEL_FILENAME}")
joblib.dump(tfidf, VECTORIZER_FILENAME)
print(f"Đã lưu bộ vector hóa TF-IDF thành: {VECTORIZER_FILENAME}")