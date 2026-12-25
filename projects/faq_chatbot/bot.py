import json
from pathlib import Path
from ai_toolkit.math_utils import dot
from ai_toolkit.nlp import TfidfVectorizer


class FAQBot:
    def __init__(self):
        kb_path = Path(__file__).parent / "kb.json"
        self.faqs = json.loads(kb_path.read_text(encoding="utf-8"))
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform([item["q"] for item in self.faqs])

    def ask(self, query):
        q_vec = self.vectorizer.transform([query])[0]
        best_idx = max(range(len(self.faqs)), key=lambda i: dot(q_vec, self.matrix[i]))
        return self.faqs[best_idx]["a"]


if __name__ == "__main__":
    bot = FAQBot()
    print(bot.ask("Are there any external dependencies?"))
