# AI Project Toolkit

A pure-Python, zero-dependency Machine Learning, Neural Network, and NLP toolkit with 6 runnable AI mini-projects.

## Packages
- `ai_toolkit.preprocessing`: `train_test_split`, `StandardScaler`, `MinMaxScaler`, `LabelEncoder`, `OneHotEncoder`, `SimpleImputer`
- `ai_toolkit.linear_models`: `LinearRegression`, `Ridge`, `Lasso`, `LogisticRegression`, `Perceptron`
- `ai_toolkit.neighbors`: `KNeighborsClassifier`, `KNeighborsRegressor`, distance metrics
- `ai_toolkit.clustering`: `KMeans`, `DBSCAN`, `silhouette_score`
- `ai_toolkit.trees`: `DecisionTreeClassifier`, `RandomForestClassifier`
- `ai_toolkit.neural`: `Dense`, `Sequential`, `ReLU`, `Sigmoid`, `Tanh`, `MSELoss`, `BinaryCrossEntropyLoss`, `SGD`, `Adam`
- `ai_toolkit.nlp`: `WordTokenizer`, `CountVectorizer`, `TfidfVectorizer`, `MultinomialNB`, `SentimentAnalyzer`
- `ai_toolkit.metrics`: Classification & regression metrics
- `ai_toolkit.datasets`: `make_classification`, `make_regression`, `make_blobs`

## Mini-Projects
1. `projects/spam_classifier`
2. `projects/house_price_predictor`
3. `projects/customer_segmentation`
4. `projects/sentiment_dashboard`
5. `projects/xor_neural_net`
6. `projects/faq_chatbot`

## Quickstart
```bash
python -m unittest discover -s tests
python -m ai_toolkit.cli --demo
```
