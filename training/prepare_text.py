import argparse
import os
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize and balance fake news CSV dataset.")
    parser.add_argument("--input", default="raw_data/WELFake_Dataset.csv", help="Path to raw CSV")
    parser.add_argument("--output", default="data/news.csv", help="Output balanced CSV path")
    parser.add_argument("--samples-per-class", type=int, default=7000)
    parser.add_argument("--no-flip-labels", action="store_true", help="Disable WELFake 0/1 label inversion")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.input).dropna(subset=["text", "label"])
    if "title" in df.columns:
        df["text"] = (df["title"].fillna("") + ". " + df["text"].astype(str)).str.strip()
    else:
        df["text"] = df["text"].astype(str).str.strip()

    df["label"] = df["label"].astype(int)
    if not args.no_flip_labels:
        # WELFake uses 0=Fake, 1=Real; normalize to 0=REAL, 1=FAKE
        df["label"] = df["label"].map({0: 1, 1: 0})

    real_df = df[df["label"] == 0].sample(n=args.samples_per_class, random_state=args.seed)
    fake_df = df[df["label"] == 1].sample(n=args.samples_per_class, random_state=args.seed)
    clean_df = pd.concat([real_df, fake_df]).sample(frac=1, random_state=args.seed)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    clean_df[["text", "label"]].to_csv(args.output, index=False)
    print(f"Saved {args.output} | Distribution (0=REAL, 1=FAKE): {clean_df['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
