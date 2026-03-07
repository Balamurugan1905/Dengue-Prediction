from flask import Flask, render_template, jsonify, request
import requests
import pandas as pd
import joblib
import json

app = Flask(__name__)

API_KEY = "c1765a1b4405fd3a3bc26bc4ecc8ed45"

model = joblib.load("dengue_model.pkl")


with open("model_metrics.json") as f:
    metrics = json.load(f)

# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html", metrics=metrics)


# MAP + TABLE DATA
@app.route("/cities-data")
def cities_data():

    city_list = [
        "Chennai","Madurai","Coimbatore","Delhi","Mumbai",
        "Bangalore","Hyderabad","Kolkata","Pune","Ahmedabad",
        "Jaipur","Lucknow","Bhopal","Patna","Thiruvananthapuram"
    ]

    results = []

    for city in city_list:

        url = f"https://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={API_KEY}&units=metric"

        response = requests.get(url).json()

        if "main" not in response:
            continue

        temp = float(response["main"]["temp"])
        humidity = float(response["main"]["humidity"])

        rainfall = 0
        if "rain" in response:
            rainfall = float(response["rain"].get("1h",0))

        data = {
            "Lag_1":2,"Lag_2":1,"Lag_3":1,"Rolling_Mean_3":2,
            "Temp":temp,"Temp_Lag1":temp,"Temp_Rolling_3":temp,
            "preci":rainfall,"LAI":1,"Latitude":0,"Longitude":0,
            "district_enc":1,"season":1,"Case_Growth":1,
            "climate_risk":temp*rainfall,"Outbreak_Lag1":0
        }

        df = pd.DataFrame([data])

        df = df[['Lag_1','Lag_2','Lag_3','Rolling_Mean_3','Temp',
        'Temp_Lag1','Temp_Rolling_3','preci','LAI','Latitude',
        'Longitude','district_enc','season','Case_Growth',
        'climate_risk','Outbreak_Lag1']]

        prob = float(model.predict_proba(df)[0][1])

        if prob < 0.3:
            risk = "Low"
        elif prob < 0.6:
            risk = "Moderate"
        else:
            risk = "High"

        results.append({
            "city": city,
            "temp": temp,
            "humidity": humidity,
            "rainfall": rainfall,
            "risk": risk,
            "prob": round(prob*100,2)
        })

    return jsonify(results)


# SEARCH CITY
@app.route("/predict", methods=["POST"])
def predict():

    city = request.form["city"]

    url = f"https://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={API_KEY}&units=metric"

    response = requests.get(url).json()

    if "main" not in response:
        return render_template("index.html", result={"city":"City not found"})

    temp = float(response["main"]["temp"])
    humidity = float(response["main"]["humidity"])

    rainfall = 0
    if "rain" in response:
        rainfall = float(response["rain"].get("1h",0))

    data = {
        "Lag_1":2,"Lag_2":1,"Lag_3":1,"Rolling_Mean_3":2,
        "Temp":temp,"Temp_Lag1":temp,"Temp_Rolling_3":temp,
        "preci":rainfall,"LAI":1,"Latitude":0,"Longitude":0,
        "district_enc":1,"season":1,"Case_Growth":1,
        "climate_risk":temp*rainfall,"Outbreak_Lag1":0
    }

    df = pd.DataFrame([data])

    df = df[['Lag_1','Lag_2','Lag_3','Rolling_Mean_3','Temp',
    'Temp_Lag1','Temp_Rolling_3','preci','LAI','Latitude',
    'Longitude','district_enc','season','Case_Growth',
    'climate_risk','Outbreak_Lag1']]

    prob = float(model.predict_proba(df)[0][1])

    if prob < 0.3:
        risk = "Low"
    elif prob < 0.6:
        risk = "Moderate"
    else:
        risk = "High"

    result = {
        "city": city,
        "temp": temp,
        "humidity": humidity,
        "rainfall": rainfall,
        "probability": round(prob*100,2),
        "risk": risk
    }

    return render_template("index.html", result=result, metrics=metrics)


if __name__ == "__main__":
    app.run(debug=True)