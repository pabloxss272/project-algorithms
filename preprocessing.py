import pandas as pd


def preprocess_data(file_path):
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


def load_vocabulary(file_path):
    return pd.read_csv(
        file_path,
        keep_default_na=False,
        na_values=[""],
        dtype={"word": str}
    )


if __name__ == "__main__":
    df = preprocess_data("unigram_freq.csv")

    df.to_csv("data/vocabulary.csv", index=False)