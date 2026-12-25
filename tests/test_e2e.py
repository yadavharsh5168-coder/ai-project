import unittest
from ai_toolkit.datasets import make_classification
from ai_toolkit.metrics import accuracy_score
from ai_toolkit.preprocessing import StandardScaler, train_test_split
from ai_toolkit.trees import RandomForestClassifier


class TestEndToEnd(unittest.TestCase):
    def test_full_ml_pipeline(self):
        X, y = make_classification(n_samples=80, n_features=3, random_state=99)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=99)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        clf = RandomForestClassifier(n_estimators=7, max_depth=4, random_state=99).fit(X_tr_s, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te_s))
        self.assertGreaterEqual(acc, 0.85)


if __name__ == "__main__":
    unittest.main()
