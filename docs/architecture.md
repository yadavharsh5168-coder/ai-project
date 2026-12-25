# Architecture Overview

`ai_toolkit` is organized into focused, zero-dependency subpackages:
- `base.py`: `BaseEstimator` and `TransformerMixin`
- `math_utils.py`: Vector and matrix primitives
- `preprocessing/`: Splitting, scaling, encoding, imputation
- `linear_models/`, `neighbors/`, `clustering/`, `trees/`: Classical ML algorithms
- `neural/`: Layers, activations, losses, optimizers, `Sequential`
- `nlp/`: Tokenization, vectorization, Naive Bayes, sentiment analysis
