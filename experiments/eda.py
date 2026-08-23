import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. LOAD DATASET
# =========================================================

df = pd.read_csv(
    "data/spam.csv",
    encoding="latin-1"
)


# =========================================================
# 2. COMBINE MESSAGE COLUMNS
# =========================================================

extra_cols = [
    "Unnamed: 2",
    "Unnamed: 3",
    "Unnamed: 4"
]

df["message"] = (
    df[["v2"] + extra_cols]
    .fillna("")
    .astype(str)
    .agg(" ".join, axis=1)
    .str.strip()
)


# =========================================================
# 3. KEEP ONLY REQUIRED COLUMNS
# =========================================================

df = df[
    ["v1", "message"]
]


df = df.rename(
    columns={
        "v1": "label"
    }
)


# =========================================================
# 4. REMOVE DUPLICATES
# =========================================================

df = df.drop_duplicates()


# =========================================================
# 5. BASIC DATASET INFORMATION
# =========================================================

print("\n")
print("=" * 60)

print("DATASET INFORMATION")

print("=" * 60)

print(
    f"Total messages: {len(df)}"
)

print(
    f"Total spam messages: "
    f"{sum(df['label'] == 'spam')}"
)

print(
    f"Total ham messages: "
    f"{sum(df['label'] == 'ham')}"
)


# =========================================================
# 6. CHECK MISSING VALUES
# =========================================================

print("\n")
print("=" * 60)

print("MISSING VALUES")

print("=" * 60)

print(
    df.isnull().sum()
)


# =========================================================
# 7. SPAM VS HAM COUNT
# =========================================================

label_counts = df["label"].value_counts()


print("\n")
print("=" * 60)

print("SPAM VS HAM")

print("=" * 60)

print(
    label_counts
)


# =========================================================
# 8. GRAPH 1 — SPAM VS HAM
# =========================================================

plt.figure(
    figsize=(7, 5)
)

plt.bar(
    label_counts.index,
    label_counts.values
)

plt.title(
    "Spam vs Ham Messages"
)

plt.xlabel(
    "Message Type"
)

plt.ylabel(
    "Number of Messages"
)

plt.tight_layout()

plt.show()


# =========================================================
# 9. MESSAGE LENGTH
# =========================================================

df["message_length"] = (
    df["message"]
    .str.len()
)


print("\n")
print("=" * 60)

print("MESSAGE LENGTH")

print("=" * 60)

print(
    df["message_length"].describe()
)


# =========================================================
# 10. GRAPH 2 — MESSAGE LENGTH DISTRIBUTION
# =========================================================

plt.figure(
    figsize=(8, 5)
)

plt.hist(
    df["message_length"],
    bins=50
)

plt.title(
    "Message Length Distribution"
)

plt.xlabel(
    "Message Length"
)

plt.ylabel(
    "Number of Messages"
)

plt.tight_layout()

plt.show()


# =========================================================
# 11. MESSAGE LENGTH BY CLASS
# =========================================================

plt.figure(
    figsize=(8, 5)
)

plt.boxplot(
    [
        df[
            df["label"] == "ham"
        ]["message_length"],

        df[
            df["label"] == "spam"
        ]["message_length"]
    ],

    labels=[
        "Ham",
        "Spam"
    ]
)

plt.title(
    "Message Length: Spam vs Ham"
)

plt.xlabel(
    "Message Type"
)

plt.ylabel(
    "Message Length"
)

plt.tight_layout()

plt.show()


# =========================================================
# 12. AVERAGE MESSAGE LENGTH
# =========================================================

average_length = (
    df.groupby("label")["message_length"]
    .mean()
)


print("\n")
print("=" * 60)

print("AVERAGE MESSAGE LENGTH")

print("=" * 60)

print(
    average_length
)


# =========================================================
# 13. WORD COUNT
# =========================================================

df["word_count"] = (
    df["message"]
    .str.split()
    .str.len()
)


# =========================================================
# 14. AVERAGE WORD COUNT
# =========================================================

average_words = (
    df.groupby("label")["word_count"]
    .mean()
)


print("\n")
print("=" * 60)

print("AVERAGE WORD COUNT")

print("=" * 60)

print(
    average_words
)


# =========================================================
# 15. GRAPH 3 — WORD COUNT
# =========================================================

plt.figure(
    figsize=(8, 5)
)

plt.boxplot(
    [
        df[
            df["label"] == "ham"
        ]["word_count"],

        df[
            df["label"] == "spam"
        ]["word_count"]
    ],

    labels=[
        "Ham",
        "Spam"
    ]
)

plt.title(
    "Word Count: Spam vs Ham"
)

plt.xlabel(
    "Message Type"
)

plt.ylabel(
    "Number of Words"
)

plt.tight_layout()

plt.show()


# =========================================================
# 16. FINAL SUMMARY
# =========================================================

print("\n")
print("=" * 60)

print("EDA COMPLETED")

print("=" * 60)

print(
    "Dataset analysis completed successfully."
)