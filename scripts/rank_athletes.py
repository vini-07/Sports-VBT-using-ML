import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Load athlete data (ensure the path is correct)
df = pd.read_csv("results/athlete_metrics_combined.csv")

# Normalize 'pv' and 'tpv' to a 0-1 range
scaler = MinMaxScaler()
df[["pv_norm", "tpv_norm"]] = scaler.fit_transform(df[["pv", "tpv"]])

# Calculate BMI (Body Mass Index)
df["BMI"] = df["weight_kg"] / (df["height_cm"] / 100) ** 2

# Define BMI ranges and scores
def bmi_score(bmi):
    if bmi < 18.5:
        return -10  # Underweight
    elif 18.5 <= bmi < 24.9:
        return 10  # Normal weight
    elif 24.9 <= bmi < 29.9:
        return 5   # Overweight
    else:
        return -5  # Obese

# Apply BMI scoring
df["bmi_score"] = df["BMI"].apply(bmi_score)

# Define the performance score formula
# We're now incorporating the normalized values of pv and tpv into the final score
df["score"] = (df["pv_norm"] * 50) - (df["tpv_norm"] * 15) + (df["bmi_score"] * 5)

# Rank athletes by their score
df["rank"] = df["score"].rank(ascending=False, method="min")

# Display results
print("🏋️ Athlete Ranking Summary:")
print(df[["name", "pv", "tpv", "BMI", "bmi_score", "score", "rank"]])

# Visualize Performance Scores
plt.figure(figsize=(10, 6))
plt.barh(df["name"], df["score"], color='skyblue')
plt.xlabel("Performance Score")
plt.title("Athlete Performance Scores")
plt.gca().invert_yaxis()  # Highest score at the top
plt.show()

# Visualize Peak Velocity (pv) vs Time to Peak Velocity (tpv)
plt.figure(figsize=(10, 6))
plt.scatter(df["pv"], df["tpv"], color='green', s=100)
for i, name in enumerate(df["name"]):
    plt.text(df["pv"].iloc[i], df["tpv"].iloc[i], name, fontsize=12, ha='right')
plt.xlabel("Peak Velocity (pv)")
plt.ylabel("Time to Peak Velocity (tpv)")
plt.title("Peak Velocity vs Time to Peak Velocity")
plt.grid(True)
plt.show()

# Visualize BMI vs Performance Score
plt.figure(figsize=(10, 6))
plt.scatter(df["BMI"], df["score"], color='orange', s=100)
for i, name in enumerate(df["name"]):
    plt.text(df["BMI"].iloc[i], df["score"].iloc[i], name, fontsize=12, ha='right')
plt.xlabel("BMI")
plt.ylabel("Performance Score")
plt.title("BMI vs Performance Score")
plt.grid(True)
plt.show()

