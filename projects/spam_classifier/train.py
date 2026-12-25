import json
from pathlib import Path
from ai_toolkit.nlp import CountVectorizer, MultinomialNB


def train_and_predict(samples):
    data_path = Path(__file__).parent / "data.json"
    records = json.loads(data_path.read_text(encoding="utf-8"))
    texts = [r[0] for r in records]
    labels = [r[1] for r in records]
    vec = CountVectorizer()
    X = vec.fit_transform(texts)
    clf = MultinomialNB(alpha=1.0).fit(X, labels)
    return clf.predict(vec.transform(samples))


if __name__ == "__main__":
    print(train_and_predict(["Win free cash now", "Team meeting tomorrow"]))
