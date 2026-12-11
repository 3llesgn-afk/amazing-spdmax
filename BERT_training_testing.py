
# ============================================================
# NO MAN'S SKY: BERT TRAINING, TESTING, AND ALL-REVIEW PREDICTIONS
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

# ----------------------------
# 1. CONFIGURATION
# ----------------------------
RANDOM_SEED = 42
MODEL_NAME = "bert-base-uncased"
DATASET_FILE = "NoMansSky_VADER_Sentiment.csv"
OUTPUT_DIR = "NoMansSky_BERT_Final"
RESULTS_DIR = "NoMansSky_Results"

TEST_SIZE = 0.20
EPOCHS = 3
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
MAX_LENGTH = 128

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

os.makedirs(RESULTS_DIR, exist_ok=True)

print("Device:", "GPU" if torch.cuda.is_available() else "CPU")

# ----------------------------
# 2. LOAD AND PREPARE DATASET
# ----------------------------
df = pd.read_csv(DATASET_FILE)

required_columns = [
    "Review",
    "Date Posted",
    "Update",
    "Clean Review",
    "Period",
    "Sentiment Score",
    "Sentiment",
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

df = df[required_columns].copy()

df = df.dropna(
    subset=["Clean Review", "Sentiment", "Period"]
).copy()

df["Clean Review"] = (
    df["Clean Review"].astype(str).str.strip()
)

df["Sentiment"] = (
    df["Sentiment"].astype(str).str.strip().str.title()
)

df["Period"] = df["Period"].astype(str).str.strip()

df = df[df["Clean Review"] != ""].copy()

sentiment_order = ["Negative", "Neutral", "Positive"]

unexpected_labels = (
    set(df["Sentiment"].unique()) - set(sentiment_order)
)

if unexpected_labels:
    raise ValueError(
        f"Unexpected sentiment labels: {sorted(unexpected_labels)}"
    )

if df.empty:
    raise ValueError(
        "No usable reviews remain after cleaning."
    )

# Convert sentiment labels into numerical labels for BERT.
label_encoder = LabelEncoder()
df["Label"] = label_encoder.fit_transform(df["Sentiment"])

print("\nDATASET INFORMATION")
print("-------------------")
print("Total usable reviews:", len(df))
print("\nSentiment counts:")

print(
    df["Sentiment"]
    .value_counts()
    .reindex(sentiment_order, fill_value=0)
)

label_mapping = {
    int(i): str(label)
    for i, label in enumerate(label_encoder.classes_)
}

id2label = label_mapping
label2id = {
    label: idx for idx, label in id2label.items()
}

print("\nLabel mapping:", id2label)

df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "BERT_Prepared_Dataset.csv"
    ),
    index=False,
)

# ----------------------------
# 3. STRATIFIED 80/20 SPLIT
# ----------------------------
class_counts = df["Label"].value_counts()

if len(class_counts) != 3 or (class_counts < 2).any():
    raise ValueError(
        "Each sentiment class must have at least 2 reviews "
        "for a stratified split."
    )

n_test = int(np.ceil(len(df) * TEST_SIZE))
n_train = len(df) - n_test

if n_test < 3 or n_train < 3:
    raise ValueError(
        "The dataset is too small to include all 3 classes "
        "in both subsets."
    )

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=df["Label"],
)

train_df = train_df.copy()
test_df = test_df.copy()

print("\nDATASET SPLIT")
print("-------------")
print(
    f"Training reviews: {len(train_df)} "
    f"({len(train_df) / len(df) * 100:.2f}%)"
)
print(
    f"Testing reviews: {len(test_df)} "
    f"({len(test_df) / len(df) * 100:.2f}%)"
)

for subset_name, subset in [
    ("Training", train_df),
    ("Testing", test_df),
]:
    counts = (
        subset["Sentiment"]
        .value_counts()
        .reindex(sentiment_order, fill_value=0)
    )

    percentages = (
        counts / len(subset) * 100
    ).round(2)

    print(f"\n{subset_name} sentiment distribution:")

    print(
        pd.DataFrame({
            "Count": counts,
            "Percentage": percentages,
        })
    )

    if (counts == 0).any():
        raise ValueError(
            f"{subset_name} set is missing a sentiment class."
        )

train_df.to_csv(
    os.path.join(RESULTS_DIR, "BERT_Training_Data.csv"),
    index=False,
)

test_df.to_csv(
    os.path.join(RESULTS_DIR, "BERT_Testing_Data.csv"),
    index=False,
)

# ----------------------------
# 4. TOKENIZER AND DATASETS
# ----------------------------
print("\nLoading pretrained BERT model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def prepare_hf_dataset(dataframe):
    hf_data = pd.DataFrame({
        "text": dataframe["Clean Review"].astype(str).tolist(),
        "labels": dataframe["Label"].astype(int).tolist(),
    })

    dataset = Dataset.from_pandas(
        hf_data,
        preserve_index=False,
    )

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    dataset = dataset.map(
        tokenize_batch,
        batched=True,
    )

    dataset = dataset.remove_columns(["text"])
    dataset.set_format("torch")

    return dataset


train_dataset = prepare_hf_dataset(train_df)
test_dataset = prepare_hf_dataset(test_df)
all_dataset = prepare_hf_dataset(df)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label=id2label,
    label2id=label2id,
)

# ----------------------------
# 5. FINE-TUNE BERT
# ----------------------------
print("\nStarting BERT training...")

training_args = TrainingArguments(
    output_dir=os.path.join(
        RESULTS_DIR,
        "BERT_Checkpoints",
    ),
    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    weight_decay=0.01,
    save_strategy="no",
    report_to="none",
    seed=RANDOM_SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    processing_class=tokenizer,
)

trainer.train()

print("\nBERT training completed.")

# ----------------------------
# 6. EVALUATE ON HELD-OUT TEST DATA
# ----------------------------
print("\nEvaluating BERT on the held-out test set...")

test_output = trainer.predict(test_dataset)

test_predicted_ids = np.argmax(
    test_output.predictions,
    axis=1,
)

test_true_ids = test_output.label_ids

accuracy = accuracy_score(
    test_true_ids,
    test_predicted_ids,
)

precision, recall, f1, _ = precision_recall_fscore_support(
    test_true_ids,
    test_predicted_ids,
    labels=list(range(len(label_encoder.classes_))),
    average="weighted",
    zero_division=0,
)

print("\nBERT TEST RESULTS")
print("=================")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

metrics_df = pd.DataFrame([{
    "Accuracy": accuracy,
    "Weighted Precision": precision,
    "Weighted Recall": recall,
    "Weighted F1-score": f1,
}])

metrics_df.to_csv(
    os.path.join(RESULTS_DIR, "BERT_Test_Metrics.csv"),
    index=False,
)

report = classification_report(
    test_true_ids,
    test_predicted_ids,
    labels=list(range(len(label_encoder.classes_))),
    target_names=list(label_encoder.classes_),
    output_dict=True,
    zero_division=0,
)

pd.DataFrame(report).transpose().to_csv(
    os.path.join(
        RESULTS_DIR,
        "BERT_Evaluation_Report.csv",
    ),
    index=True,
    index_label="Sentiment/Metric",
)

cm = confusion_matrix(
    test_true_ids,
    test_predicted_ids,
    labels=list(range(len(label_encoder.classes_))),
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_,
)

disp.plot(cmap="Blues", values_format="d")

plt.title("BERT Sentiment Classification - Test Set")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "BERT_Confusion_Matrix.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close()

test_results = test_df[
    ["Date Posted", "Update", "Clean Review", "Period"]
].copy()

test_results["True Sentiment"] = (
    label_encoder.inverse_transform(test_true_ids)
)

test_results["BERT Predicted Sentiment"] = (
    label_encoder.inverse_transform(test_predicted_ids)
)

test_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "BERT_Test_Predictions.csv",
    ),
    index=False,
)

# ----------------------------
# 7. SAVE FINE-TUNED MODEL
# ----------------------------
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(
    "\nSaved fine-tuned model and tokenizer to:",
    OUTPUT_DIR,
)

# ----------------------------
# 8. PREDICT ALL USABLE REVIEWS
# ----------------------------
# These predictions are separate from test-only evaluation.
# The trained model predicts all usable reviews for the
# full pre-update versus post-update research comparison.

print("\nPredicting sentiment for all usable reviews...")

all_output = trainer.predict(all_dataset)

all_predicted_ids = np.argmax(
    all_output.predictions,
    axis=1,
)

all_predicted_sentiments = (
    label_encoder.inverse_transform(all_predicted_ids)
)

all_predictions = df[
    ["Date Posted", "Update", "Clean Review", "Period"]
].copy()

all_predictions["BERT Predicted Sentiment"] = (
    all_predicted_sentiments
)

all_predictions.to_csv(
    os.path.join(
        RESULTS_DIR,
        "BERT_NoMansSky_Predictions.csv",
    ),
    index=False,
)

# ----------------------------
# 9. SENTIMENT PERCENTAGES BY PERIOD
# ----------------------------
def normalize_period(value):
    value = str(value).strip().lower()

    if "pre" in value or "before" in value:
        return "Pre-Update"

    if "post" in value or "after" in value:
        return "Post-Update"

    return None


percent_df = all_predictions.copy()

percent_df["Period Group"] = (
    percent_df["Period"].apply(normalize_period)
)

unmapped = percent_df.loc[
    percent_df["Period Group"].isna(),
    "Period",
].unique()

if len(unmapped) > 0:
    raise ValueError(
        "Could not map these Period values to "
        "Pre-Update/Post-Update: "
        + str(list(unmapped))
    )

period_order = ["Pre-Update", "Post-Update"]

sentiment_order_for_results = [
    "Positive",
    "Negative",
    "Neutral",
]

period_totals = (
    percent_df.groupby("Period Group")
    .size()
    .reindex(period_order)
)

if period_totals.isna().any():
    raise ValueError(
        "The dataset must contain both pre-update "
        "and post-update reviews."
    )

counts = pd.crosstab(
    percent_df["Period Group"],
    percent_df["BERT Predicted Sentiment"],
).reindex(
    index=period_order,
    columns=sentiment_order_for_results,
    fill_value=0,
)

percentages = counts.div(period_totals, axis=0) * 100
percentages.index.name = "Period"

percentages.to_csv(
    os.path.join(
        RESULTS_DIR,
        "BERT_Sentiment_Percentages_By_Period.csv",
    )
)

print("\nBERT-PREDICTED SENTIMENT PERCENTAGES BY PERIOD")
print("==============================================")
print("Period totals:")
print(period_totals.astype(int))
print("\nPercentage table:")
print(percentages.round(2))

# ----------------------------
# 10. FINAL SUMMARY
# ----------------------------
print("\n" + "=" * 55)
print("BERT TRAINING AND PREDICTION COMPLETED")
print("=" * 55)

print(f"Training reviews: {len(train_df)}")
print(f"Testing reviews: {len(test_df)}")
print(f"All-review predictions: {len(all_predictions)}")

print("Results folder:", RESULTS_DIR)
print("Saved model folder:", OUTPUT_DIR)

print("\nOutputs:")

for filename in [
    "BERT_Prepared_Dataset.csv",
    "BERT_Training_Data.csv",
    "BERT_Testing_Data.csv",
    "BERT_Test_Metrics.csv",
    "BERT_Evaluation_Report.csv",
    "BERT_Confusion_Matrix.png",
    "BERT_Test_Predictions.csv",
    "BERT_NoMansSky_Predictions.csv",
    "BERT_Sentiment_Percentages_By_Period.csv",
]:
    print("-", filename)
