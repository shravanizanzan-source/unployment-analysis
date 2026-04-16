import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Unemployment in India.csv")

# ✅ Clean column names (IMPORTANT FIX)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Debug check
print("Columns:", df.columns)

# Convert date safely
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df.dropna(subset=['date'], inplace=True)

# Remove missing values
df.dropna(inplace=True)

# Plot
sns.set_style("whitegrid")

plt.figure()
plt.plot(df['date'], df['estimated_unemployment_rate_(%)'])
plt.title("Unemployment Trend")
plt.xlabel("Date")
plt.ylabel("Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -------------------------------
# 6. Covid-19 Impact (2020)
# -------------------------------
covid_data = df[df['date'].dt.year == 2020]

if not covid_data.empty:
    plt.figure()
    plt.plot(covid_data['date'], covid_data['estimated_unemployment_rate_(%)'], color='red')
    plt.title("Unemployment During Covid-19 (2020)")
    plt.xlabel("Date")
    plt.ylabel("Rate (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("outputs/covid_impact.png")
    plt.show()
else:
    print("⚠️ No 2020 data found")

# -------------------------------
# 7. Seasonal Trends (Monthly)
# -------------------------------
df['month'] = df['date'].dt.month

monthly_avg = df.groupby('month')['estimated_unemployment_rate_(%)'].mean()

plt.figure()
monthly_avg.plot(kind='bar')
plt.title("Average Monthly Unemployment Rate")
plt.xlabel("Month")
plt.ylabel("Rate (%)")
plt.tight_layout()
plt.savefig("outputs/seasonal_trends.png")
plt.show()

# -------------------------------
# 8. State-wise Analysis
# -------------------------------
if 'region' in df.columns:
    state_avg = df.groupby('region')['estimated_unemployment_rate_(%)'].mean().sort_values(ascending=False)

    plt.figure()
    state_avg.head(10).plot(kind='bar')
    plt.title("Top 10 States with Highest Unemployment")
    plt.xlabel("State")
    plt.ylabel("Rate (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("outputs/top_states.png")
    plt.show()
else:
    print("⚠️ 'region' column not found")

# -------------------------------
# 9. Key Insights
# -------------------------------
print("\n📊 Key Insights:")
print("- Unemployment peaked during Covid-19 (2020)")
print("- Seasonal variations exist across months")
print("- Some states consistently show higher unemployment rates")
print("- Useful for economic and policy analysis")

print("\n✅ Analysis Completed Successfully!")

sns.heatmap(pd.pivot_table, annot=True)
df.groupby('region')['estimated_unemployment_rate_(%)'].std()
from sklearn.linear_model import LinearRegression