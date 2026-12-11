# ============================================================
# NO MAN'S SKY: BERT RESEARCH RESULTS
#
# Generates:
# 1. Sentiment counts and percentage CSV
# 2. Three sentiment percentage comparison graphs
# 3. Six word clouds (2 periods x 3 sentiments)
# 4. Chi-square test result table image
# 5. Observed-count contingency table image
# 6. Expected-count table image
#
# This script does NOT train BERT.
# ============================================================

import os
import re
import math

import pandas as pd
import matplotlib.pyplot as plt

from wordcloud import WordCloud, STOPWORDS
from scipy.stats import chi2_contingency


# ----------------------------
# 1. CONFIGURATION
# ----------------------------

RESULTS_DIR = "NoMansSky_Results"

PREDICTIONS_FILE = os.path.join(
    RESULTS_DIR,
    "BERT_NoMansSky_Predictions.csv",
)

RANDOM_SEED = 42

period_order = ["Pre-Update", "Post-Update"]

sentiment_order = [
    "Positive",
    "Negative",
    "Neutral",
]

# Colors used in the comparison graphs.
period_colors = [
    "#3984CE",  # Pre-Update: blue
    "#F29A38",  # Post-Update: orange
]

os.makedirs(RESULTS_DIR, exist_ok=True)


# ----------------------------
# 2. LOAD ALL-REVIEW PREDICTIONS
# ----------------------------

df = pd.read_csv(PREDICTIONS_FILE)

required_columns = [
    "Clean Review",
    "Period",
    "BERT Predicted Sentiment",
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

df = df.dropna(subset=required_columns).copy()

df["Clean Review"] = (
    df["Clean Review"].astype(str).str.strip()
)

df["Period"] = df["Period"].astype(str).str.strip()

df["BERT Predicted Sentiment"] = (
    df["BERT Predicted Sentiment"]
    .astype(str)
    .str.strip()
    .str.title()
)

df = df[df["Clean Review"] != ""].copy()

unexpected_sentiments = (
    set(df["BERT Predicted Sentiment"].unique())
    - set(sentiment_order)
)

if unexpected_sentiments:
    raise ValueError(
        "Unexpected BERT sentiment labels: "
        + str(sorted(unexpected_sentiments))
    )


def normalize_period(value):
    value = str(value).strip().lower()

    if "pre" in value or "before" in value:
        return "Pre-Update"

    if "post" in value or "after" in value:
        return "Post-Update"

    return None


df["Period Group"] = df["Period"].apply(normalize_period)

unmapped_periods = df.loc[
    df["Period Group"].isna(),
    "Period",
].unique()

if len(unmapped_periods) > 0:
    raise ValueError(
        "Could not map these Period values to "
        "Pre-Update/Post-Update: "
        + str(list(unmapped_periods))
    )

if not set(period_order).issubset(
    set(df["Period Group"].unique())
):
    raise ValueError(
        "The predictions file must contain both periods."
    )

print("All-review predictions loaded:", len(df))

print("\nReview counts by period:")

print(
    df["Period Group"]
    .value_counts()
    .reindex(period_order, fill_value=0)
)


# ----------------------------
# 3. SENTIMENT COUNTS AND PERCENTAGES BY PERIOD
# ----------------------------

period_totals = (
    df.groupby("Period Group")
    .size()
    .reindex(period_order)
)

sentiment_counts = pd.crosstab(
    df["Period Group"],
    df["BERT Predicted Sentiment"],
).reindex(
    index=period_order,
    columns=sentiment_order,
    fill_value=0,
)

# Calculate each sentiment's percentage within its own period.
sentiment_percentages = (
    sentiment_counts.div(period_totals, axis=0) * 100
)

sentiment_percentages.index.name = "Period"

# Include both counts and formatted percentages in one CSV.
sentiment_summary = pd.DataFrame(index=period_order)
sentiment_summary.index.name = "Period"

for sentiment in sentiment_order:
    sentiment_summary[f"{sentiment} Count"] = (
        sentiment_counts[sentiment]
    )

    sentiment_summary[f"{sentiment} Percentage"] = (
        sentiment_percentages[sentiment].map(
            lambda value: f"{value:.2f}%"
        )
    )

sentiment_summary["Total Reviews"] = period_totals

sentiment_summary.to_csv(
    os.path.join(
        RESULTS_DIR,
        "BERT_Sentiment_Percentages_By_Period.csv",
    )
)

print("\nBERT-PREDICTED SENTIMENT COUNTS AND PERCENTAGES")
print("================================================")
print(sentiment_summary)


# ----------------------------
# 4. GENERATE THREE COMPARISON GRAPHS
# ----------------------------

for sentiment in sentiment_order:

    values = sentiment_percentages.loc[
        period_order,
        sentiment,
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        period_order,
        values.values,
        color=period_colors,
        width=0.55,
    )

    ax.set_title(
        f"{sentiment} Sentiment: "
        "Pre-Update vs Post-Update"
    )

    ax.set_xlabel("Period")
    ax.set_ylabel("Percentage of Reviews Within Period")
    ax.set_ylim(0, 100)

    # Display the percentage above each bar.
    for bar, value in zip(bars, values.values):
        label_y = min(value + 2, 98)

        ax.annotate(
            f"{value:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, label_y),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            clip_on=False,
        )

    ax.margins(x=0.15)
    fig.tight_layout()

    filename = os.path.join(
        RESULTS_DIR,
        f"{sentiment}_Sentiment_Percentage_Comparison.png",
    )

    fig.savefig(
        filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    print("Saved:", filename)


# ----------------------------
# 5. GENERATE SIX WORD CLOUDS
# ----------------------------

custom_stopwords = set(STOPWORDS)

custom_stopwords.update({
    "game",
    "games",
    "play",
    "played",
    "playing",
    "update",
    "updates",
    "get",
    "got",
    "one",
    "really",
    "still",
    "even",
    "much",
    "also",
    "make",
    "made",
    "time",
    "thing",
    "things",
})

for period in period_order:
    for sentiment in sentiment_order:

        subset = df[
            (df["Period Group"] == period)
            & (
                df["BERT Predicted Sentiment"]
                == sentiment
            )
        ]

        text = " ".join(
            subset["Clean Review"]
            .dropna()
            .astype(str)
        ).strip()

        # Remove all one-letter and two-letter words.
        # Words with 3 or more characters are retained.
        text = re.sub(r"\b[a-zA-Z]{1,2}\b", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            print(
                f"Skipping {period} / {sentiment}: "
                "no words remaining after filtering."
            )
            continue

        wordcloud = WordCloud(
            width=1600,
            height=900,
            background_color="white",
            stopwords=custom_stopwords,
            collocations=False,
            max_words=150,
            min_font_size=10,
            random_state=RANDOM_SEED,
        ).generate(text)

        fig, ax = plt.subplots(figsize=(12, 7))

        ax.imshow(
            wordcloud,
            interpolation="bilinear",
        )

        ax.axis("off")

        ax.set_title(
            f"{period} - {sentiment} Reviews",
            fontsize=16,
        )

        fig.tight_layout()

        period_filename = period.replace("-", "_")

        filename = os.path.join(
            RESULTS_DIR,
            f"WordCloud_{period_filename}_{sentiment}.png",
        )

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.show()
        plt.close(fig)

        print("Saved:", filename)


# ----------------------------
# 6. CHI-SQUARE TEST OF INDEPENDENCE
# ----------------------------

# Rows: Pre-Update and Post-Update
# Columns: Positive, Negative, Neutral
# The test uses observed counts, not percentages.

contingency_table = sentiment_counts.reindex(
    index=period_order,
    columns=sentiment_order,
    fill_value=0,
)

chi2, p_value, degrees_of_freedom, expected = (
    chi2_contingency(
        contingency_table,
        correction=False,
    )
)

expected_df = pd.DataFrame(
    expected,
    index=period_order,
    columns=sentiment_order,
)

expected_counts_ok = bool(
    (expected >= 5).all()
)

# Calculate Cramer's V effect size.
# V = sqrt(chi-square / (N * min(rows - 1, columns - 1)))
observed_array = contingency_table.to_numpy()
total_reviews = int(observed_array.sum())

number_of_rows, number_of_columns = observed_array.shape
minimum_dimension = min(
    number_of_rows - 1,
    number_of_columns - 1,
)

if total_reviews <= 0 or minimum_dimension <= 0:
    raise ValueError(
        "Cannot calculate Cramer's V: "
        "the contingency table does not have valid dimensions or counts."
    )

cramers_v = math.sqrt(
    chi2 / (total_reviews * minimum_dimension)
)

# Conventional Cohen-style interpretation guidelines
# when the smaller table dimension is 1.
if cramers_v < 0.10:
    effect_size_interpretation = "Negligible"
elif cramers_v < 0.30:
    effect_size_interpretation = "Small"
elif cramers_v < 0.50:
    effect_size_interpretation = "Medium"
else:
    effect_size_interpretation = "Large"


if p_value < 0.05:
    interpretation = (
        "A statistically significant difference was found "
        "in the distribution of BERT-predicted sentiment "
        "categories between the 60-day pre-update and "
        "post-update periods."
    )
else:
    interpretation = (
        "No statistically significant difference was found "
        "in the distribution of BERT-predicted sentiment "
        "categories between the 60-day pre-update and "
        "post-update periods."
    )


# ----------------------------
# 7. PREPARE CHI-SQUARE RESULTS
# ----------------------------

chi_square_results = pd.DataFrame([{
    "Test": "Chi-square test of independence",
    "Chi-square statistic": chi2,
    "Degrees of freedom": degrees_of_freedom,
    "P-value": p_value,
    "Significance level": 0.05,
    "Total reviews (N)": total_reviews,
    "Cramer's V": cramers_v,
    "Effect size interpretation": effect_size_interpretation,
    "All expected cell counts >= 5": expected_counts_ok,
    "Statistically significant": bool(p_value < 0.05),
    "Interpretation": interpretation,
}])


# ----------------------------
# 8. SAVE CHI-SQUARE TABLES AS PNG IMAGES
# ----------------------------

def save_dataframe_as_table(
    dataframe,
    title,
    filename,
    value_format=None,
    figure_size=(10, 4),
):
    """
    Save a DataFrame as a high-resolution PNG table.
    """

    fig, ax = plt.subplots(figsize=figure_size)
    ax.axis("off")

    display_df = dataframe.copy()

    if value_format is not None:
        display_df = display_df.map(value_format)

    table = ax.table(
        cellText=display_df.values,
        rowLabels=display_df.index,
        colLabels=display_df.columns,
        cellLoc="center",
        rowLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.15, 1.8)

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        pad=20,
    )

    fig.tight_layout()

    output_path = os.path.join(RESULTS_DIR, filename)

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    print("Saved:", output_path)


# A. Observed counts: the 2 x 3 contingency table.
observed_display = contingency_table.astype(int)

save_dataframe_as_table(
    dataframe=observed_display,
    title="Observed Counts: Pre-Update vs Post-Update",
    filename="BERT_Chi_Square_Observed_Counts.png",
    figure_size=(9, 4),
)


# B. Expected counts under the null hypothesis.
save_dataframe_as_table(
    dataframe=expected_df,
    title="Expected Counts: Chi-Square Test of Independence",
    filename="BERT_Chi_Square_Expected_Counts.png",
    value_format=lambda value: f"{value:.2f}",
    figure_size=(9, 4),
)


# C. Chi-square test results, including Cramer's V.
results_rows = [
    ["Test", "Chi-square test of independence"],
    ["Chi-square statistic", f"{chi2:.4f}"],
    ["Degrees of freedom", str(degrees_of_freedom)],
    ["P-value", f"{p_value:.6g}"],
    ["Significance level", "0.05"],
    ["Total reviews (N)", f"{total_reviews:,}"],
    ["Cramer's V", f"{cramers_v:.4f}"],
    ["Effect size interpretation", effect_size_interpretation],
    ["All expected cell counts >= 5", str(expected_counts_ok)],
    ["Statistically significant", str(p_value < 0.05)],
    ["Interpretation", interpretation],
]

results_table_df = pd.DataFrame(
    results_rows,
    columns=["Measure", "Result"],
)

fig, ax = plt.subplots(figsize=(12, 6))
ax.axis("off")

results_table = ax.table(
    cellText=results_table_df.values,
    colLabels=results_table_df.columns,
    cellLoc="left",
    colLoc="center",
    loc="center",
    colWidths=[0.30, 0.70],
)

results_table.auto_set_font_size(False)
results_table.set_fontsize(9)
results_table.scale(1.0, 1.65)

ax.set_title(
    "Chi-Square Test of Independence: Results",
    fontsize=14,
    fontweight="bold",
    pad=20,
)

fig.text(
    0.5,
    0.025,
    "Cramer's V guidelines for a 2 x 3 table: "
    "< 0.10 negligible, 0.10-<0.30 small, "
    "0.30-<0.50 medium, >= 0.50 large. "
    "Interpret effect size in the context of the study.",
    ha="center",
    fontsize=8,
)

fig.tight_layout(rect=[0, 0.07, 1, 1])

results_filename = os.path.join(
    RESULTS_DIR,
    "BERT_Chi_Square_Test_Results.png",
)

fig.savefig(
    results_filename,
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close(fig)

print("Saved:", results_filename)


# ----------------------------
# 9. DISPLAY CHI-SQUARE RESULTS
# ----------------------------

print("\nCHI-SQUARE TEST OF INDEPENDENCE")
print("================================")

print("\nObserved counts (2 x 3 contingency table):")
print(contingency_table)

print("\nExpected counts:")
print(expected_df.round(2))

print(f"\nChi-square statistic: {chi2:.4f}")
print(f"Degrees of freedom: {degrees_of_freedom}")
print(f"P-value: {p_value:.6g}")
print(f"Significance level: 0.05")
print(f"Total reviews (N): {total_reviews}")
print(f"Cramer's V: {cramers_v:.4f}")
print("Effect size interpretation:", effect_size_interpretation)

print(
    "All expected cell counts >= 5:",
    expected_counts_ok,
)

print("Interpretation:", interpretation)

if not expected_counts_ok:
    print(
        "WARNING: At least one expected cell count "
        "is below 5. Interpret the chi-square "
        "approximation cautiously."
    )


# ----------------------------
# 10. FINAL SUMMARY
# ----------------------------

print("\n" + "=" * 55)
print("BERT RESEARCH RESULTS COMPLETED")
print("=" * 55)

print("Results folder:", RESULTS_DIR)

print("Generated outputs:")
print("- BERT_Sentiment_Percentages_By_Period.csv")
print("- Positive_Sentiment_Percentage_Comparison.png")
print("- Negative_Sentiment_Percentage_Comparison.png")
print("- Neutral_Sentiment_Percentage_Comparison.png")
print("- 6 WordCloud PNG files")
print("- BERT_Chi_Square_Test_Results.png")
print("- BERT_Chi_Square_Observed_Counts.png")
print("- BERT_Chi_Square_Expected_Counts.png")
