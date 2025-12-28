from flask import Flask, request, render_template
import joblib

app = Flask(__name__)
vectorizer = joblib.load('model/tfidf_rt.joblib')
model= joblib.load('model/rt_model.joblib')
@app.route('/')
def home():
    return render_template(
        'login.html',
        prediction_text="",
        status=""
    )
@app.route('/predict',methods=['POST'])
def predict():
    username = request.form.get('username', "")
    password = request.form.get('password', "")

    payload = username + "" + password

    x = vectorizer.transform([payload])
    prediction = model.predict(x)[0]

    if prediction == 1:
        KQ = "Phát hiện đây là truy vấn SQL Injection"
        status = "danger"
    else:
        KQ = "Không phát hiện SQL Injection"
        status = "success"
    return render_template(
        "login.html",
        prediction_text = KQ,
        status = status
    )
if __name__ == "__main__":
    app.run(debug=True)