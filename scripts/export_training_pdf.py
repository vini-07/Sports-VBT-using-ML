# scripts/export_training_pdf.py

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

df = pd.read_csv("results/training_recommendations.csv")

output = "results/athlete_training_report.pdf"
c = canvas.Canvas(output, pagesize=A4)
width, height = A4

for idx, row in df.iterrows():
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 50, f"Athlete: {row['name']}")

    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"Peak Velocity (PV): {row['pv']}")
    c.drawString(50, height - 100, f"Time to Peak Velocity (TPV): {row['tpv']}")
    c.drawString(50, height - 120, f"BMI: {round(row['bmi'], 2)}")

    c.setFont("Helvetica", 11)
    y = height - 160
    for line in row["training_plan"].split("\n"):
        c.drawString(60, y, line.strip())
        y -= 15
        if y < 100:
            c.showPage()
            y = height - 50
    c.showPage()

c.save()
print(f"📄 Report generated at {output}")






