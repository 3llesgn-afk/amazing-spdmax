
import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ==============================
# 1. LOAD CLEANED DATASET
# ==============================

df = pd.read_csv("NoMansSky_Cleaned_Dataset.csv")

# Keep only the required columns
df = df[
    ["Review", "Date Posted", "Update", "Clean Review", "Period"]
].copy()

# ==============================
# 2. VADER SENTIMENT ANALYSIS
# ==============================

analyzer = SentimentIntensityAnalyzer()

# Get VADER compound sentiment score
df["Sentiment Score"] = df["Clean Review"].apply(
    lambda text: analyzer.polarity_scores(text)["compound"]
)

# Assign sentiment category
def classify_sentiment(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["Sentiment Score"].apply(classify_sentiment)

# ==============================
# 3. SAVE VADER DATASET
# ==============================

df.to_csv("NoMansSky_VADER_Sentiment.csv", index=False)

# ==============================
# 4. SENTIMENT STATISTICS
# ==============================

sentiment_order = ["Positive", "Negative", "Neutral"]

period_order = ["Before Frontiers", "After Frontiers"]

# Create statistics for each period
stats = []

for period in period_order:
    period_df = df[df["Period"] == period]

    sentiment_counts = (
        period_df["Sentiment"]
        .value_counts()
        .reindex(sentiment_order, fill_value=0)
    )

    stats.append({
        "Period": period,
        "Positive": sentiment_counts["Positive"],
        "Negative": sentiment_counts["Negative"],
        "Neutral": sentiment_counts["Neutral"],
        "Total Reviews": len(period_df)
    })

# Calculate overall sentiment counts
overall_counts = (
    df["Sentiment"]
    .value_counts()
    .reindex(sentiment_order, fill_value=0)
)

stats.append({
    "Period": "Overall",
    "Positive": overall_counts["Positive"],
    "Negative": overall_counts["Negative"],
    "Neutral": overall_counts["Neutral"],
    "Total Reviews": len(df)
})

# Create statistics DataFrame
stats_df = pd.DataFrame(stats)

# Save statistics CSV
stats_df.to_csv("Total_Sentiments.csv", index=False)

# ==============================
# 5. GRAPH
# ==============================

# Get counts for Pre-Frontiers and Post-Frontiers
graph_df = stats_df[stats_df["Period"].isin(period_order)]

positive = graph_df["Positive"].values
negative = graph_df["Negative"].values
neutral = graph_df["Neutral"].values

x = range(len(period_order))
width = 0.23

plt.figure(figsize=(10, 6))

bars_positive = plt.bar(
    [i - width for i in x],
    positive,
    width,
    label="Positive",
    color="green"
)

bars_negative = plt.bar(
    list(x),
    negative,
    width,
    label="Negative",
    color="red"
)

bars_neutral = plt.bar(
    [i + width for i in x],
    neutral,
    width,
    label="Neutral",
    color="gray"
)

# Add actual count labels above each bar
for bars in [bars_positive, bars_negative, bars_neutral]:
    for bar in bars:
        height = bar.get_height()

        plt.annotate(
            f"{int(height):,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )

plt.title("Total Sentiment Distribution of No Man's Sky Reviews")
plt.xlabel("Period")
plt.ylabel("Number of Reviews")

plt.xticks(list(x), period_order)

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig("Total_Sentiments.png", dpi=300)
plt.show()

# ==============================
# 6. FINAL RESULTS
# ==============================

print("\nVADER Sentiment Analysis Results")
print("--------------------------------")

print(stats_df.to_string(index=False))

print("\nFiles Created:")
print("NoMansSky_VADER_Sentiment.csv")
print("Total_Sentiments.csv")
print("Total_Sentiments.png")
