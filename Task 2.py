import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("Unemployment in India.csv")
df.columns = df.columns.str.strip()
df = df.dropna()
df['Date'] = pd.to_datetime(
    df['Date'].astype(str).str.strip(),
    dayfirst=True,
    errors='coerce'
)
df = df.dropna(subset=['Date'])
print("First 5 Rows:")
print(df.head())
print("\nDataset Information:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())
plt.figure(figsize=(12, 6))
sns.lineplot(
    data=df,
    x='Date',
    y='Estimated Unemployment Rate (%)'
)
plt.title("Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
df['Period'] = np.where(
    df['Date'] < '2020-03-01',
    'Before COVID-19',
    'During COVID-19'
)
covid_analysis = df.groupby('Period')[
    'Estimated Unemployment Rate (%)'
].mean()
print("\nCOVID-19 Impact:")
print(covid_analysis)
covid_analysis.plot(
    kind='bar',
    figsize=(8, 5),
    color=['skyblue', 'orange']
)
plt.title("Unemployment Before and During COVID-19")
plt.ylabel("Average Unemployment Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
state_analysis = df.groupby('Region')[
    'Estimated Unemployment Rate (%)'
].mean().sort_values(ascending=False)
plt.figure(figsize=(12, 8))
sns.barplot(
    x=state_analysis.values,
    y=state_analysis.index
)
plt.title("Average Unemployment Rate by State")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("State")
plt.tight_layout()
plt.show()
df['Month'] = df['Date'].dt.month
monthly_analysis = df.groupby('Month')[
    'Estimated Unemployment Rate (%)'
].mean()
plt.figure(figsize=(10, 5))
sns.lineplot(
    x=monthly_analysis.index,
    y=monthly_analysis.values,
    marker='o'
)
plt.title("Monthly Unemployment Trends")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.xticks(range(1, 13))
plt.grid(True)
plt.tight_layout()
plt.show()
if 'Area' in df.columns:
    area_analysis = df.groupby('Area')[
        'Estimated Unemployment Rate (%)'
    ].mean()
    area_analysis.plot(
        kind='bar',
        figsize=(8, 5),
        color=['lightgreen', 'orange']
    )
    plt.title("Rural vs Urban Unemployment")
    plt.xlabel("Area")
    plt.ylabel("Average Unemployment Rate (%)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()
numeric_df = df.select_dtypes(include=np.number)
plt.figure(figsize=(10, 6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()
print("\nKEY INSIGHTS")
print("1. Unemployment rates changed over time.")
print("2. COVID-19 had a significant impact on employment.")
print("3. Unemployment rates varied across different states.")
print("4. Rural and urban unemployment showed differences.")
print("5. Monthly trends help identify seasonal patterns.")
