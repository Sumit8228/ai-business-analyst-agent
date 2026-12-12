
import pandas as pd
from pathlib import Path

print("=" * 50)
print("       AI BUSINESS INTELLIGENCE ANALYST")
print("=" * 50)

# Step 1: Create sample business data
data = {
    "Region": ["West", "North", "South", "East", "West", "North"],
    "Service_Line": [
        "Technology", "Consulting", "Technology",
        "Consulting", "Consulting", "Technology"
    ],
    "Revenue": [150000, 120000, 180000, 90000, 110000, 140000],
    "Expenses": [90000, 70000, 100000, 60000, 65000, 85000]
}

df = pd.DataFrame(data)

# Step 2: Calculate profit
df["Profit"] = df["Revenue"] - df["Expenses"]

# Step 3: Calculate business KPIs
total_revenue = df["Revenue"].sum()
total_expenses = df["Expenses"].sum()
total_profit = df["Profit"].sum()

# Step 4: Identify top-performing region
region_performance = (
    df.groupby("Region")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

top_region = region_performance.index[0]

# Step 5: Display business analysis
print("\nBUSINESS PERFORMANCE SUMMARY")
print("-" * 50)

print(f"Total Revenue: Rs. {total_revenue:,.0f}")
print(f"Total Expenses: Rs. {total_expenses:,.0f}")
print(f"Total Profit: Rs. {total_profit:,.0f}")

print(f"\nTop Performing Region: {top_region}")

print("\nREVENUE BY REGION")
print("-" * 50)

print(region_performance.to_string())

print("\nAnalysis completed successfully!")
