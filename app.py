import streamlit as st
import requests
import folium
from streamlit_folium import st_folium
from geopy.distance import geodesic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import random
import json
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="MoodPlaces AI", layout="wide")

# ---------------- SESSION STATE ----------------
if "places_data" not in st.session_state:
    st.session_state.places_data = None
    st.session_state.lat = None
    st.session_state.lon = None
    st.session_state.page = 1

# ---------------- DARK / LIGHT TOGGLE ----------------
dark_mode = st.sidebar.checkbox("🌙 Dark Mode", value=True)

if dark_mode:
    bg_style = "linear-gradient(135deg, #0f2027, #203a43, #2c5364)"
    text_color = "white"
else:
    bg_style = "linear-gradient(135deg, #f5f7fa, #c3cfe2)"
    text_color = "black"

st.markdown(f"""
<style>
.main {{
    background: {bg_style};
    color: {text_color};
}}
.card {{
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(15px);
    border-radius: 20px;
    padding: 15px;
    margin-bottom: 20px;
    transition: 0.3s;
}}
.card:hover {{
    transform: translateY(-5px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.4);
}}
img {{
    border-radius: 15px;
}}
</style>
""", unsafe_allow_html=True)

# ---------------- MOOD NLP MODEL ----------------
training_texts = [
    "work", "office", "meeting", "study", "coding",
    "date", "romantic dinner", "girlfriend",
    "hungry", "snack", "fast food",
    "friends", "hangout", "shopping",
    "family", "kids", "picnic"
]

training_labels = [
    "Work","Work","Work","Work","Work",
    "Date","Date","Date",
    "Quick Bite","Quick Bite","Quick Bite",
    "Hangout","Hangout","Hangout",
    "Family","Family","Family"
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(training_texts)
model = MultinomialNB()
model.fit(X, training_labels)

def predict_mood(text):
    text = text.lower()
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]

MOOD_MAP = {
    "Work": "cafe",
    "Date": "restaurant",
    "Quick Bite": "fast_food",
    "Hangout": "mall",
    "Family": "park"
}

# ---------------- SIDEBAR ----------------
st.sidebar.title("🔍 Search Settings")

city = st.sidebar.text_input("Enter City")
feeling = st.sidebar.text_input("How are you feeling?")
radius = st.sidebar.slider("Search Radius (km)", 1, 10, 3)

mood = None
if feeling:
    mood = predict_mood(feeling)
    st.sidebar.success(f"Predicted Mood: {mood}")

# ---------------- LOCATION FUNCTIONS ----------------
def get_lat_long(city):
    url = "https://nominatim.openstreetmap.org/search"
    params = {"q": city, "format": "json"}
    headers = {"User-Agent": "moodplaces-app"}
    response = requests.get(url, params=params, headers=headers)
    data = response.json()
    if len(data) == 0:
        return None, None
    return float(data[0]["lat"]), float(data[0]["lon"])

def search_places(lat, lon, amenity, radius):
    overpass_url = "https://overpass-api.de/api/interpreter"
    query = f"""
    [out:json];
    node["amenity"="{amenity}"](around:{radius*1000},{lat},{lon});
    out;
    """
    response = requests.post(overpass_url, data={"data": query})
    data = response.json()
    return data.get("elements", [])

def get_image(keyword):
    return f"https://source.unsplash.com/400x300/?{keyword}"

REVIEWS = [
    "Amazing ambience and great service!",
    "Very popular place, loved the atmosphere.",
    "Highly recommended for a relaxing time.",
    "Affordable and cozy spot.",
    "Perfect place for spending quality time."
]

# ---------------- FAVORITES ----------------
FAV_FILE = "favorites.json"

def load_favorites():
    if os.path.exists(FAV_FILE):
        with open(FAV_FILE, "r") as f:
            return json.load(f)
    return []

def save_favorite(place):
    data = load_favorites()
    if place not in data:
        data.append(place)
        with open(FAV_FILE, "w") as f:
            json.dump(data, f, indent=4)

# ---------------- MAIN ----------------
st.title("🎯 Mood-Based Nearby Places Recommender")

if st.button("Find Places"):

    if not city or not mood:
        st.error("Enter city and describe your mood")
        st.stop()

    with st.spinner("🔎 Finding best places..."):

        lat, lon = get_lat_long(city)

        if lat is None:
            st.error("City not found")
            st.stop()

        amenity = MOOD_MAP[mood]
        places = search_places(lat, lon, amenity, radius)

        place_list = []
        for p in places:
            name = p.get("tags", {}).get("name", "Unknown Place")
            plat = p["lat"]
            plon = p["lon"]
            distance = geodesic((lat, lon), (plat, plon)).km
            place_list.append((name, plat, plon, distance))

        place_list.sort(key=lambda x: x[3])

        st.session_state.places_data = place_list
        st.session_state.lat = lat
        st.session_state.lon = lon
        st.session_state.page = 1

# ---------------- DISPLAY RESULTS ----------------
if st.session_state.places_data:

    per_page = 6
    start = (st.session_state.page - 1) * per_page
    end = start + per_page
    current_places = st.session_state.places_data[start:end]

    st.subheader("✨ Recommended Places")

    cols = st.columns(3)

    for idx, (name, plat, plon, distance) in enumerate(current_places):

        col = cols[idx % 3]

        with col:
            rating = round(random.uniform(3.8, 5.0), 1)
            review = random.choice(REVIEWS)
            image_url = get_image(mood)

            st.markdown(f"""
            <div class="card">
                <img src="{image_url}" width="100%">
                <h4>📍 {name}</h4>
                <p>📏 {distance:.2f} km away</p>
                <p>⭐ {rating}</p>
                <p>💬 {review}</p>
            </div>
            """, unsafe_allow_html=True)

            if st.button("❤️ Save", key=name):
                save_favorite({"name": name, "city": city, "mood": mood})
                st.success("Saved to Favorites!")

    # Pagination
    if end < len(st.session_state.places_data):
        if st.button("Load More"):
            st.session_state.page += 1

    # Map
    st.subheader("🗺️ Map View")
    m = folium.Map(location=[st.session_state.lat, st.session_state.lon], zoom_start=13)
    for name, plat, plon, _ in st.session_state.places_data[:10]:
        folium.Marker([plat, plon], popup=name).add_to(m)
    st_folium(m, width=900, height=500)

# ---------------- FAVORITES ----------------
st.subheader("❤️ Saved Favorites")

favorites = load_favorites()
if favorites:
    for fav in favorites:
        st.write(f"📍 {fav['name']} ({fav['city']}) - Mood: {fav['mood']}")
else:
    st.info("No favorites saved yet.")
