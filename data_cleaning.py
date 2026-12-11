
import pandas as pd
import re
from langdetect import detect, LangDetectException
import matplotlib.pyplot as plt


# =========================================================
# 1. LOAD RAW DATASET
# =========================================================

df = pd.read_csv("No Mans Sky Reviews.csv")

raw_total = len(df)


# =========================================================
# 2. REMOVE BLANK / INVALID REVIEWS
# =========================================================

# Count missing reviews
missing_reviews = df["Review"].isna().sum()

# Convert Review to string
df["Review"] = df["Review"].fillna("").astype(str)

# Count blank reviews (includes previously missing reviews)
blank_reviews = (df["Review"].str.strip() == "").sum()

# Remove blank reviews
df = df[df["Review"].str.strip() != ""]


# =========================================================
# 3. REMOVE DUPLICATE REVIEWS
# =========================================================

before_duplicates = len(df)

df = df.drop_duplicates(subset=["Review"])

duplicates_removed = before_duplicates - len(df)


# =========================================================
# 4. VALIDATE DATES
# =========================================================

df["Date Posted"] = pd.to_datetime(
    df["Date Posted"],
    errors="coerce"
)

# Count invalid dates BEFORE removing them
invalid_dates = df["Date Posted"].isna().sum()

# Remove invalid dates
df = df.dropna(subset=["Date Posted"])


# =========================================================
# 5. CLEAN REVIEW TEXT
# =========================================================

def clean_text(text):

    # keep casing
    # VADER can utilize capitalization for emphasis and intensity

    # Remove URLs
    text = re.sub(r"\bhttp\S+|www\S+|https\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Keep English alphabet and spaces, and punctuation
    # text = re.sub(r"[^a-zA-Z\s\(\)\.\,\!\&\-]", " ", text)

    # Keep English alphabet, spaces, and . ! & ?
    text = re.sub(r"[^a-zA-Z\s.!&?]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Create Clean Review variable
df["Clean Review"] = df["Review"].apply(clean_text)


# =========================================================
# 6. REMOVE REVIEWS THAT BECAME EMPTY
# =========================================================

# Count empty reviews BEFORE removing them
empty_reviews = (df["Clean Review"].str.strip() == "").sum()

df = df[df["Clean Review"].str.strip() != ""]


# =========================================================
# 7. REMOVE NON-ENGLISH REVIEWS
# =========================================================

def is_english(text):

    try:
        return detect(text) == "en"

    except LangDetectException:
        return False

    except Exception:
        return False


# Detect language
df["English"] = df["Clean Review"].apply(is_english)

# Count non-English reviews
non_english = (df["English"] == False).sum()

# Keep English reviews only
df = df[df["English"] == True]

# Remove temporary column
df = df.drop(columns=["English"])


# =========================================================
# 8. REMOVE VERY SHORT REVIEWS
# =========================================================

# Count reviews containing fewer than 3 words
short_reviews = (
    df["Clean Review"].str.split().str.len() < 3
).sum()

# Remove very short reviews
df = df[
    df["Clean Review"].str.split().str.len() >= 3
]


# =========================================================
# 9. TOTAL AFTER CLEANING
# =========================================================

after_cleaning = len(df)


# =========================================================
# 10. FILTER PRE-FRONTIERS REVIEWS
# =========================================================
#
# July 3, 2021 → August 31, 2021
#
# =========================================================

pre_start = pd.Timestamp("2021-07-03")
pre_end = pd.Timestamp("2021-08-31 23:59:59")

before_frontiers = df[
    (df["Date Posted"] >= pre_start) &
    (df["Date Posted"] <= pre_end)
].copy()


# =========================================================
# 11. FILTER POST-FRONTIERS REVIEWS
# =========================================================
#
# September 1, 2021 → October 30, 2021
#
# =========================================================

post_start = pd.Timestamp("2021-09-01")
post_end = pd.Timestamp("2021-10-30 23:59:59")

after_frontiers = df[
    (df["Date Posted"] >= post_start) &
    (df["Date Posted"] <= post_end)
].copy()


# =========================================================
# 12. ADD PERIOD VARIABLE
# =========================================================

before_frontiers["Period"] = "Before Frontiers"

after_frontiers["Period"] = "After Frontiers"


# =========================================================
# 13. COMBINE BOTH GROUPS
# =========================================================

final_df = pd.concat(
    [before_frontiers, after_frontiers],
    ignore_index=True
)


# =========================================================
# 14. KEEP ONLY VARIABLES USED IN THE STUDY
# =========================================================

final_df = final_df[
    [
        "Review",
        "Date Posted",
        "Update",
        "Clean Review",
        "Period"
    ]
].copy()


# =========================================================
# 15. FINAL COUNTS
# =========================================================

cleaned_total = len(final_df)

before_total = len(
    final_df[
        final_df["Period"] == "Before Frontiers"
    ]
)

after_total = len(
    final_df[
        final_df["Period"] == "After Frontiers"
    ]
)


# =========================================================
# 16. CREATE DATASET ANALYSIS
# =========================================================

analysis_data = [

    # Original Dataset
    [
        "Original Dataset",
        "Total Reviews",
        raw_total
    ],

    # Exclusions
    [
        "Exclusions",
        "Total Missing/Blank Reviews",
        blank_reviews
    ],

    [
        "Exclusions",
        "Total Duplicates",
        duplicates_removed
    ],

    [
        "Exclusions",
        "Total Invalid Dates",
        invalid_dates
    ],

    [
        "Exclusions",
        "Total Empty Reviews After Text Cleaning",
        empty_reviews
    ],

    [
        "Exclusions",
        "Total Non-English Reviews",
        non_english
    ],

    [
        "Exclusions",
        "Total Short Reviews Removed",
        short_reviews
    ],

    # Raw vs Cleaned
    [
        "Raw vs Cleaned",
        "Total After Cleaning",
        after_cleaning
    ],

    [
        "Raw vs Cleaned",
        "Total Cleaned (After Pre/Post Filtering)",
        cleaned_total
    ],

    # Pre vs Post
    [
        "Pre vs Post",
        "Before Frontiers",
        before_total
    ],

    [
        "Pre vs Post",
        "After Frontiers",
        after_total
    ]
]


analysis_df = pd.DataFrame(
    analysis_data,
    columns=[
        "Category",
        "Measure",
        "Count"
    ]
)


# =========================================================
# 17. SAVE FINAL CLEANED DATASET
# =========================================================

final_df.to_csv(
    "NoMansSky_Cleaned_Dataset.csv",
    index=False
)


# =========================================================
# 18. SAVE DATASET ANALYSIS
# =========================================================

analysis_df.to_csv(
    "Dataset_Analysis.csv",
    index=False
)


# =========================================================
# 19. CREATE PRE VS POST BAR GRAPH
# =========================================================

periods = [
    "Before Frontiers",
    "After Frontiers"
]

counts = [
    before_total,
    after_total
]

plt.figure(figsize=(8, 5))

# Different colors for each bar
bars = plt.bar(
    periods,
    counts,
    color=["#4C78A8", "#F58518"]
)

plt.title(
    "No Man's Sky Reviews Before and After Frontiers"
)

plt.xlabel("Period")

plt.ylabel("Number of Reviews")

# Display total count above each bar
for bar in bars:

    height = bar.get_height()

    plt.annotate(
        f"{int(height):,}",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

plt.tight_layout()

plt.savefig(
    "Pre_Post_Review_Count.png",
    dpi=300
)

plt.show()


# =========================================================
# 20. DISPLAY DATASET ANALYSIS IN TERMINAL
# =========================================================

print("\n========================================")
print("DATASET ANALYSIS")
print("========================================")

print(analysis_df.to_string(index=False))


# =========================================================
# 21. FILES CREATED
# =========================================================

print("\n========================================")
print("FILES CREATED")
print("========================================")

print("NoMansSky_Cleaned_Dataset.csv")
print("Dataset_Analysis.csv")
print("Pre_Post_Review_Count.png")
