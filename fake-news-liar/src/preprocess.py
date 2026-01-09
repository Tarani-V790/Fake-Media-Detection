import pandas as pd

COLUMNS = [
    "id", "label", "statement", "subject", "speaker", "job",
    "state", "party", "barely_true", "false",
    "half_true", "mostly_true", "pants_on_fire", "context"
]

LABEL_MAP = {
    "pants-fire": 0,
    "false": 0,
    "barely-true": 0,
    "half-true": 1,
    "mostly-true": 1,
    "true": 1
}

def load_data(path):
    df = pd.read_csv(path, sep="\t", names=COLUMNS)
    df = df[["statement", "label"]]
    df["label"] = df["label"].map(LABEL_MAP)
    df = df.dropna()
    return df
