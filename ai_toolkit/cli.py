import argparse
from ai_toolkit import __version__
from ai_toolkit.datasets import make_classification
from ai_toolkit.linear_models import LogisticRegression
from ai_toolkit.metrics import accuracy_score
from ai_toolkit.preprocessing import train_test_split


def run_quick_demo():
    X, y = make_classification(n_samples=60, n_features=2, random_state=7)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=7)
    clf = LogisticRegression(lr=0.1, epochs=200).fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    return acc


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ai-toolkit")
    parser.add_argument("--version", action="store_true", help="Print version")
    parser.add_argument("--demo", action="store_true", help="Run quick ML demo")
    args = parser.parse_args(argv)
    if args.version:
        print(f"ai-toolkit {__version__}")
    elif args.demo:
        acc = run_quick_demo()
        print(f"Demo LogisticRegression accuracy: {acc:.2f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
