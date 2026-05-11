from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os
import joblib
import math

app = Flask(__name__)
CORS(app)

# ================= LOAD MODEL =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "real_estate_price_predictor.pkl")
model = joblib.load(model_path)

# ================= METRO DATA (EXPANDED) =================
metro_stations = [
    {"name": "Rajiv Chowk", "lat": 28.6328, "lon": 77.2197},
    {"name": "Kashmere Gate", "lat": 28.6675, "lon": 77.2280},
    {"name": "AIIMS", "lat": 28.5672, "lon": 77.2100},
    {"name": "Huda City Centre", "lat": 28.4595, "lon": 77.0266},
    {"name": "Noida Sector 18", "lat": 28.5706, "lon": 77.3242},
    {"name": "Botanical Garden", "lat": 28.5643, "lon": 77.3341},
    {"name": "Dwarka Sector 21", "lat": 28.5510, "lon": 77.0570},
    {"name": "Janakpuri West", "lat": 28.6210, "lon": 77.0870},
    {"name": "Vaishali", "lat": 28.6456, "lon": 77.3390},
    {"name": "Inderlok", "lat": 28.6730, "lon": 77.1700},

    # 🔥 MORE STATIONS
    {"name": "New Delhi", "lat": 28.6430, "lon": 77.2190},
    {"name": "Karol Bagh", "lat": 28.6519, "lon": 77.1909},
    {"name": "Saket", "lat": 28.5245, "lon": 77.2066},
    {"name": "Vishwavidyalaya", "lat": 28.6973, "lon": 77.2140},
    {"name": "Lajpat Nagar", "lat": 28.5677, "lon": 77.2431},
    {"name": "Mayur Vihar", "lat": 28.6040, "lon": 77.2950},
    {"name": "Akshardham", "lat": 28.6127, "lon": 77.2773},
    {"name": "Noida City Centre", "lat": 28.5746, "lon": 77.3560},
    {"name": "Golf Course", "lat": 28.4679, "lon": 77.1003},
    {"name": "MG Road", "lat": 28.4799, "lon": 77.0805},
    {"name": "Sikanderpur", "lat": 28.4818, "lon": 77.0921}
]

# ================= ALLOWED AREA (DELHI NCR ONLY) =================
def is_in_delhi_ncr(lat, lon):
    return (28.3 <= lat <= 28.9) and (76.8 <= lon <= 77.6)

# ================= DISTANCE =================
def calculate_distance(lat1, lon1, lat2, lon2):
    return math.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)

# ================= NEAREST METRO =================
def get_nearest_metro(lat, lon):
    nearest = None
    min_dist = float("inf")

    for metro in metro_stations:
        dist = calculate_distance(lat, lon, metro["lat"], metro["lon"])

        if dist < min_dist:
            min_dist = dist
            nearest = metro

    return nearest, min_dist

# ================= HOME =================
@app.route("/")
def home():
    return "Backend Running ✅"

# ================= DEBUG METRO =================
@app.route("/check-metro", methods=["GET"])
def check_metro():
    try:
        lat = float(request.args.get("lat"))
        lon = float(request.args.get("lon"))

        nearest_metro, dist = get_nearest_metro(lat, lon)
        encoded = max(0, int(100 - dist * 100))

        return jsonify({
            "metro_name": nearest_metro["name"],
            "distance": dist,
            "encoded_value": encoded
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# ================= PREDICT =================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # ===== INPUT =====
        area = data["area"]
        bedroom = data["bedroom"]
        balcony = data["balcony"]
        bathroom = data["bathroom"]
        city = data["city"]
        transaction = data["transaction"]
        view = data["view"]
        lat = data["lat"]
        lon = data["lng"]

        # 🚨 LOCATION VALIDATION (FIX)
        if not is_in_delhi_ncr(lat, lon):
            return jsonify({
                "error": "⚠️ Prediction only available for Delhi NCR region"
            })

        # ===== DERIVED =====
        total_area = area
        bhk_clean = bedroom
        Rate_per_sqft = 5000 + (bedroom * 200) + (balcony * 100)

        Parking_Missing = 0

        # ===== VIEW =====
        View_Park = 1 if view == "Park" else 0
        View_Pool = 1 if view == "Pool" else 0
        View_MainRoad = 1 if view == "MainRoad" else 0

        # ===== TRANSACTION =====
        is_ready_to_move = 1
        transaction_Other = 1 if transaction == "Other" else 0
        transaction_Resale = 1 if transaction == "Resale" else 0

        # ===== CITY =====
        city_Faridabad = 1 if city == "Faridabad" else 0
        city_Ghaziabad = 1 if city == "Ghaziabad" else 0
        city_Gurgaon = 1 if city == "Gurgaon" else 0
        city_Noida = 1 if city == "Noida" else 0

        # ===== METRO =====
        nearest_metro, dist = get_nearest_metro(lat, lon)
        nearest_metro_encoded = max(0, int(100 - dist * 100))

        print("Nearest Metro:", nearest_metro["name"])
        print("Encoded:", nearest_metro_encoded)

        location_encoded = 100

        # ===== FINAL ARRAY =====
        features = np.array([[ 
            bathroom, balcony, Rate_per_sqft, bedroom, total_area,
            bhk_clean, Parking_Missing, View_Park, View_Pool, View_MainRoad,
            lat, lon, is_ready_to_move, transaction_Other, transaction_Resale,
            city_Faridabad, city_Ghaziabad, city_Gurgaon, city_Noida,
            location_encoded, nearest_metro_encoded
        ]])

        # ===== PREDICT =====
        prediction = model.predict(features)[0]
        price = np.expm1(prediction)

        # ===== ADJUSTMENT =====
        price = price * (1 + bedroom * 0.05 + balcony * 0.02)

        return jsonify({
            "price": int(price),
            "nearest_metro": nearest_metro["name"]
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)