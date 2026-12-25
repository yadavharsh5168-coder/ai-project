import re


class WordTokenizer:
    def __init__(self, lowercase=True):
        self.lowercase = lowercase

    def tokenize(self, text):
        if self.lowercase:
            text = text.lower()
        return re.findall(r"[a-z0-9]+", text)


def generate_ngrams(tokens, n=2):
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
