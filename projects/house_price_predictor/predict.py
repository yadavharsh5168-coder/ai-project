from ai_toolkit.linear_models import LinearRegression
from ai_toolkit.metrics import r2_score
from ai_toolkit.preprocessing import StandardScaler, train_test_split
from projects.house_price_predictor.dataset import load_housing_data


def run_housing_pipeline():
    X, y = load_housing_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    model = LinearRegression(lr=0.05, epochs=500).fit(X_tr_s, y_tr)
    preds = model.predict(X_te_s)
    return r2_score(y_te, preds)


if __name__ == "__main__":
    print(f"R2 Score: {run_housing_pipeline():.4f}")
