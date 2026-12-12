"""Production inference for WeLoveReviews service reviews."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from transformers import pipeline

MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
# Immutable Hub commit: makes a fresh install reproducible rather than tracking main/latest.
MODEL_REVISION = "8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d"
LABEL_TO_STARS = {f"{stars} star{'s' if stars != 1 else ''}": stars for stars in range(1, 6)}


def build_sentiment_pipeline():
    """Load the pinned pretrained model exactly once for the whole run."""
    return pipeline(
        task="sentiment-analysis",
        model=MODEL_NAME,
        revision=MODEL_REVISION,
        device=-1,
    )


def add_sentiment_predictions(
    reviews: pd.DataFrame, classifier, *, batch_size: int = 16
) -> pd.DataFrame:
    """Return reviews enriched with model stars, confidence, and sentiment band."""
    required = {"review_id", "rating", "review_text"}
    missing = required.difference(reviews.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    result = reviews.copy()
    result["rating"] = pd.to_numeric(result["rating"], errors="coerce")
    result["review_text"] = result["review_text"].fillna("").astype(str).str.strip()
    if result["rating"].isna().any() or result["review_text"].eq("").any():
        raise ValueError("Ratings and review text must be non-empty and usable")

    predictions = []
    texts = result["review_text"].tolist()
    for start in range(0, len(texts), batch_size):
        predictions.extend(
            classifier(
                texts[start : start + batch_size],
                batch_size=batch_size,
                truncation=True,
            )
        )
    result["predicted_stars"] = [LABEL_TO_STARS[p["label"]] for p in predictions]
    result["sentiment"] = result["predicted_stars"].map(
        lambda stars: "negative" if stars <= 2 else "neutral" if stars == 3 else "positive"
    )
    result["model_confidence"] = [float(p["score"]) for p in predictions]
    result["model_name"] = MODEL_NAME
    result["model_revision"] = MODEL_REVISION
    return result


def run_inference(
    input_path: str | Path = "data/raw/reviews.csv",
    output_path: str | Path = "data/processed/reviews_with_sentiment.csv",
    *,
    batch_size: int = 16,
) -> pd.DataFrame:
    """Run inference once per review and write the enriched CSV."""
    input_path, output_path = Path(input_path), Path(output_path)
    reviews = pd.read_csv(input_path)
    classifier = build_sentiment_pipeline()
    enriched = add_sentiment_predictions(reviews, classifier, batch_size=batch_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path, index=False)
    print(f"Processed {len(enriched)} reviews → {output_path}")
    print(enriched["sentiment"].value_counts().reindex(
        ["positive", "neutral", "negative"], fill_value=0
    ).to_string())
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/reviews.csv")
    parser.add_argument("--output", default="data/processed/reviews_with_sentiment.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_inference(args.input, args.output, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
