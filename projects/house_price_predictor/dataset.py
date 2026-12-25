import random


def load_housing_data(n=60, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        sqft = rng.uniform(600, 3000)
        bedrooms = rng.randint(1, 5)
        price = 50000 + 150 * sqft + 15000 * bedrooms + rng.gauss(0, 5000)
        X.append([sqft, float(bedrooms)])
        y.append(price)
    return X, y
