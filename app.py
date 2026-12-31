
import pandas as pd
import numpy as np
import gradio as gr
import joblib

# LOAD MODEL
model = joblib.load("travel_cost_model.pkl")

# LOAD DATA
destinations = pd.read_csv("destinations.csv")
attractions = pd.read_csv("attractions.csv")
accommodations = pd.read_csv("accommodations.csv")
restaurants = pd.read_csv("restaurants.csv")
transport = pd.read_csv("transport_options.csv")
safety = pd.read_csv("safety_observations.csv")

# CLEAN TEXT COLUMNS
for df in [destinations, attractions, accommodations,
           restaurants, transport, safety]:

    for col in df.select_dtypes("object").columns:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()


# ML COST PREDICTION
def predict_cost(row, category):

    x = pd.DataFrame([{
        "destination_name": row["destination_name"],
        "state_or_region": row["state_or_region"],
        "destination_type": row["destination_type"],
        "climate": row["climate"],
        "cost_category": category
    }])

    return max(0, float(model.predict(x)[0]))


# MAIN FUNCTION
def travel_planner(origin, destination, people, days, mode):

    people = int(people)
    days = int(days)
    nights = max(0, days - 1)

    dest = destinations[
        destinations["destination_name"].str.lower()
        == destination.lower()
    ]

    if dest.empty:
        return "Destination not found.", pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    row = dest.iloc[0]
    did = row["destination_id"]

    # TRANSPORT COST PER PERSON
    if origin.lower() == destination.lower():
        travel_person = 0
        travel_time = 0
    else:
        routes = transport[
            (transport["origin"].str.lower() == origin.lower()) &
            (transport["destination"].str.lower() == destination.lower()) &
            (transport["transport_mode"].str.lower() == mode.lower())
        ]

        if routes.empty:
            return (
                f"No {mode} route found from {origin} to {destination}.",
                pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            )

        route = routes.sort_values("estimated_cost").iloc[0]

        travel_person = float(route["estimated_cost"]) * 2
        travel_time = float(route["estimated_duration"])

    # CHEAPEST HOTEL
    stays = accommodations[
        (accommodations["destination_id"] == did)
    ].copy()

    stays["price_per_night"] = pd.to_numeric(
        stays["price_per_night"], errors="coerce"
    )

    stays = stays.dropna(subset=["price_per_night"])

    if len(stays):
        hotel = stays.sort_values("price_per_night").iloc[0]

        rooms = int(np.ceil(people / 2))
        hotel_total = (
            float(hotel["price_per_night"]) * nights * rooms
        )

        hotel_name = hotel["name"]
        hotel_person = hotel_total / people

        stay_table = stays.head(5)

    else:
        hotel_total = 0
        hotel_person = 0
        hotel_name = "No accommodation data"
        stay_table = pd.DataFrame()

    # ML DAILY COST PER PERSON
    food_daily = predict_cost(row, "food_daily")
    local_daily = predict_cost(row, "local_transport_daily")

    food_person = food_daily * days
    local_person = local_daily * days

    # LOW-BUDGET TOURIST PLACES
    places = attractions[
        attractions["destination_id"] == did
    ].copy()

    places["rating"] = pd.to_numeric(
        places["rating"], errors="coerce"
    ).fillna(0)

    places["admission_price"] = pd.to_numeric(
        places["admission_price"], errors="coerce"
    ).fillna(0)

    # Select maximum 2 places per day
    places = places.sort_values(
        ["admission_price", "rating"],
        ascending=[True, False]
    ).head(min(days * 2, len(places)))

    entry_person = places["admission_price"].sum()

    # TOTAL PER PERSON
    total_person = (
        travel_person +
        hotel_person +
        food_person +
        local_person +
        entry_person
    )

    group_total = total_person * people

    # RESTAURANTS
    food_places = restaurants[
        restaurants["destination_id"] == did
    ].copy()

    if "rating" in food_places.columns:
        food_places["rating"] = pd.to_numeric(
            food_places["rating"], errors="coerce"
        ).fillna(0)

        food_places = food_places.sort_values(
            "rating", ascending=False
        )

    food_places = food_places.head(5)

    # SAFETY
    safe = safety[
        safety["location_id"].astype(str) == str(did)
    ]

    if safe.empty:
        safe = pd.DataFrame({
            "Information": ["No safety data available."]
        })
    else:
        safe = safe.head(5)

    # OUTPUT
    summary = f"""
# ✈️ Smart Travel Planner

### 📍 Your Trip

| Details | Information |
|---|---|
| From | {origin} |
| Destination | {destination} |
| People | {people} |
| Trip duration | {days} days |
| Hotel nights | {nights} |
| Transport | {mode} |
| One-way journey | {travel_time:.0f} minutes |

### 💰 Budget Per Person

| Expense | Amount |
|---|---:|
| Round-trip transport | ₹{travel_person:,.0f} |
| Shared accommodation | ₹{hotel_person:,.0f} |
| Food | ₹{food_person:,.0f} |
| Local transport | ₹{local_person:,.0f} |
| Tourist entry fees | ₹{entry_person:,.0f} |
| **Total per person** | **₹{total_person:,.0f}** |

# ₹{total_person:,.0f} / person

### 👥 Total Group Budget

**₹{group_total:,.0f}**

### 🏨 Budget Hotel

{hotel_name}

### 🌤️ Best Time to Visit

{row.get('best_time_to_visit', 'Not available')}

---
*Budget estimate based on the supplied datasets.
Hotel assumes two people per room. Return transport is estimated
at twice the one-way fare. Actual prices may vary.*
"""

    return summary, places, stay_table, food_places


# DROPDOWN OPTIONS
dest_list = sorted(
    destinations["destination_name"].dropna().unique().tolist()
)

origin_list = sorted(
    set(transport["origin"].dropna().unique().tolist()) |
    set(dest_list)
)

mode_list = sorted(
    transport["transport_mode"].dropna().unique().tolist()
)


# GRADIO INTERFACE
with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="blue"),
    title="Smart Travel Planner"
) as app:

    gr.Markdown("""
    # ✈️ AI SMART TRAVEL PLANNER
    ### Discover places • Estimate travel time • Plan your budget
    """)

    with gr.Row():

        origin = gr.Dropdown(
            origin_list,
            value="Chennai" if "Chennai" in origin_list else origin_list[0],
            label="📍 Starting City"
        )

        destination = gr.Dropdown(
            dest_list,
            value="Ooty" if "Ooty" in dest_list else dest_list[0],
            label="🏞️ Destination"
        )

    with gr.Row():

        people = gr.Slider(
            1, 10, value=2, step=1,
            label="👥 Number of People"
        )

        days = gr.Slider(
            1, 15, value=3, step=1,
            label="📅 Number of Days"
        )

        mode = gr.Dropdown(
            mode_list,
            value="bus" if "bus" in mode_list else mode_list[0],
            label="🚌 Transport"
        )

    button = gr.Button(
        "✨ PLAN MY TRIP",
        variant="primary",
        size="lg"
    )

    output = gr.Markdown()

    with gr.Tab("🏞️ Tourist Places"):
        places_out = gr.Dataframe(interactive=False)

    with gr.Tab("🏨 Budget Hotels"):
        hotel_out = gr.Dataframe(interactive=False)

    with gr.Tab("🍽️ Restaurants"):
        restaurant_out = gr.Dataframe(interactive=False)

    button.click(
        travel_planner,
        inputs=[origin, destination, people, days, mode],
        outputs=[output, places_out, hotel_out, restaurant_out]
    )


if __name__ == "__main__":
    app.launch(share=True)
