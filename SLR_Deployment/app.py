from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained linear regression model (model.pkl must exist)
model = pickle.load(open("SLR_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html", prediction_text="")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        years_exp = float(request.form["experience"])
        prediction = model.predict(np.array([[years_exp]]))[0]
        return render_template("index.html", prediction_text=f"Predicted Salary: {prediction:.2f}")
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
