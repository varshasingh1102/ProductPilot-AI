from textblob import TextBlob


def analyze_sentiment(review):
    """Analyze the sentiment of a customer review using TextBlob.

    Args:
        review (str): The customer review text to analyze.

    Returns:
        dict: A dictionary containing:
            - review (str): The cleaned review text.
            - polarity (float): Sentiment score from -1.0 (negative) to 1.0 (positive).
            - sentiment (str): "Positive", "Negative", or "Neutral".
    """
    # Safely handle non-string or empty/whitespace-only inputs
    if not isinstance(review, str) or not review.strip():
        return {
            "review": "",
            "polarity": 0.0,
            "sentiment": "Neutral",
        }

    cleaned_review = review.strip()
    polarity = TextBlob(cleaned_review).sentiment.polarity

    if polarity > 0:
        sentiment = "Positive"
    elif polarity < 0:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return {
        "review": cleaned_review,
        "polarity": polarity,
        "sentiment": sentiment,
    }
