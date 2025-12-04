from flask import Blueprint, render_template, request
from .predict import predict_aqi
from .aqi_classifier import classify_aqi

main = Blueprint("main", __name__)

@main.route("/")
def home():
    return render_template("index.html")

@main.route("/predict", methods=["POST"])
def predict():
    try:
        user_input = {
            "Date": float(request.form["date"]),
            "Month": float(request.form["month"]),
            "Year": float(request.form["year"]),
            "Holidays_Count": float(request.form["holidays"]),
            "Days": float(request.form["days"]),
            "PM2.5": float(request.form["pm25"]),
            "PM10": float(request.form["pm10"]),
            "NO2": float(request.form["no2"]),
            "SO2": float(request.form["so2"]),
            "CO": float(request.form["co"]),
            "Ozone": float(request.form["ozone"])
        }

        pred_value = predict_aqi(user_input)
        aqi_category = classify_aqi(pred_value)

        return render_template("index.html",
                               result=pred_value,
                               category=aqi_category)

    except Exception as e:
        return render_template("index.html", error=str(e))
