# scripts/generate_training_plan.py

import pandas as pd

# Load athlete metrics
df = pd.read_csv("results/athlete_metrics_combined.csv")

# Calculate BMI
df["bmi"] = df["weight_kg"] / ((df["height_cm"] / 100) ** 2)

# Define training plan generation logic
def generate_plan(row):
    recommendations = []

    # VBT Metric: Peak Velocity
    if row["pv"] < 0.85:
        recommendations.append(
            "🔹 Improve Peak Velocity:\n"
            "  • Jump Squats (3x6)\n"
            "  • Power Cleans (3x4)\n"
            "  • Medicine Ball Throws (4x8)"
        )

    # VBT Metric: Time to Peak Velocity
    if row["tpv"] > 0.12:
        recommendations.append(
            "🔹 Improve Time to Peak Velocity:\n"
            "  • Isometric Deadlifts (3x5 holds)\n"
            "  • Pause Squats (3x5 with 2s pause)\n"
            "  • Sled Pushes (4x20m)"
        )

    # BMI category
    if row["bmi"] < 20:
        recommendations.append(
            "🔹 Underweight (BMI < 20):\n"
            "  • Focus: Muscle mass & strength\n"
            "  • Exercises: Compound lifts (Bench, Squat, Deadlift)\n"
            "  • Nutrition: Caloric surplus"
        )
    elif row["bmi"] > 28:
        recommendations.append(
            "🔹 Overweight (BMI > 28):\n"
            "  • Focus: Fat loss & conditioning\n"
            "  • Exercises: HIIT circuits, kettlebell swings, battle ropes\n"
            "  • Nutrition: Caloric deficit + clean eating"
        )

    if not recommendations:
        recommendations.append("✅ Optimal Range: Maintain current training. Reassess in 4 weeks.")

    return "\n\n".join(recommendations)

# Apply training plan to each athlete
df["training_plan"] = df.apply(generate_plan, axis=1)

# Save CSV
df.to_csv("results/training_recommendations.csv", index=False)

print("✅ Training recommendations generated and saved in 'results/training_recommendations.csv'")




