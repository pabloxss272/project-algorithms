import csv

try:
    import pandas as pd
except ImportError:
    pd = None


def preprocess_data(file_path):
    if pd is not None:
        df = pd.read_csv(
            file_path,
            keep_default_na=False,
            na_values=[""],
            dtype={"word": str}
        )

        # Remove single characters except "a" and "i"
        df = df[
            (df["word"].str.len() > 1) |
            (df["word"].isin(["a", "i"]))
        ]

        return df.reset_index(drop=True)

    rows = []
    with open(file_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = str(row.get("word", "")).strip()
            if len(word) > 1 or word in ("a", "i"):
                rows.append((word, int(row["count"])))
    return rows


def load_vocabulary(file_path):
    if pd is not None:
        return pd.read_csv(
            file_path,
            keep_default_na=False,
            na_values=[""],
            dtype={"word": str}
        )

    rows = []
    with open(file_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = str(row.get("word", "")).strip()
            if not word:
                continue
            try:
                count = int(row["count"])
            except (ValueError, TypeError, KeyError):
                continue
            rows.append((word, count))
    return rows


if __name__ == "__main__":
    df = preprocess_data("unigram_freq.csv")

    df.to_csv("data/vocabulary.csv", index=False)