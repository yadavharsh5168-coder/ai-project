from collections import Counter
from ai_toolkit.nlp import SentimentAnalyzer


def summarize_reviews(reviews):
    sa = SentimentAnalyzer()
    labels = [sa.predict(r) for r in reviews]
    return dict(Counter(labels))


if __name__ == "__main__":
    sample = ["Great product!", "Terrible support", "Arrived on Tuesday"]
    print(summarize_reviews(sample))
