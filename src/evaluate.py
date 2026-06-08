import numpy as np

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    r2 = r2_score(y, predictions)

    mae = mean_absolute_error(
        y,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y,
            predictions
        )
    )

    return r2, mae, rmse