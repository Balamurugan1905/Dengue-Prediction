import requests
import joblib
import pandas as pd

# Load trained model
model = joblib.load("dengue_model.pkl")

API_KEY = "c1765a1b4405fd3a3bc26bc4ecc8ed45"

city = input("Enter City Name: ")

# Weather API
url = f"https://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={API_KEY}&units=metric"

response = requests.get(url).json()

if "main" not in response:
    print("City not found")
    exit()

temperature = response["main"]["temp"]
humidity = response["main"]["humidity"]

rainfall = 0
if "rain" in response:
    rainfall = response["rain"].get("1h", 0)

# Correct feature order EXACTLY as model expects
data = {
"Lag_1":2,
"Lag_2":1,
"Lag_3":1,
"Rolling_Mean_3":2,
"Temp":temperature,
"Temp_Lag1":temperature,
"Temp_Rolling_3":temperature,
"preci":rainfall,
"LAI":1,
"Latitude":0,
"Longitude":0,
"district_enc":1,
"season":1,
"Case_Growth":1,
"climate_risk":temperature * rainfall,
"Outbreak_Lag1":0
}

df = pd.DataFrame([data])

# Reorder columns exactly
df = df[
[
'Lag_1',
'Lag_2',
'Lag_3',
'Rolling_Mean_3',
'Temp',
'Temp_Lag1',
'Temp_Rolling_3',
'preci',
'LAI',
'Latitude',
'Longitude',
'district_enc',
'season',
'Case_Growth',
'climate_risk',
'Outbreak_Lag1'
]
]

# Predict
prob = model.predict_proba(df)[0][1]

# Risk classification
if prob < 0.3:
    risk = "LOW RISK"
elif prob < 0.6:
    risk = "MODERATE RISK"
else:
    risk = "HIGH RISK"

print("\n------ Dengue Prediction ------")
print("City:", city)
print("Temperature:", temperature, "°C")
print("Humidity:", humidity, "%")
print("Rainfall:", rainfall)
print("Dengue Probability:", round(prob*100,2), "%")
print("Risk Level:", risk)