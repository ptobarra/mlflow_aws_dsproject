import logging
import os
import sys
from urllib.error import URLError
from urllib.parse import urlparse

import mlflow
import numpy as np
import pandas as pd
from mlflow import sklearn as mlflow_sklearn
from mlflow.models import infer_signature
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# uv run ruff check --fix

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

RANDOM_STATE = 42


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    ## Data Ingestion - Reading the dataset -- wine quality data set

    # https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv

    csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"

    try:
        data = pd.read_csv(
            csv_url,
            sep=";",
        )
    except (URLError, pd.errors.ParserError) as e:
        logger.error("Unable to download/parse the data from %s: %s", csv_url, e)
        sys.exit(1)

    ## Split the data in train and test
    # train, test = train_test_split(data)
    train, test = train_test_split(data, test_size=0.25, random_state=RANDOM_STATE)

    train_x = train.drop({"quality"}, axis=1)
    test_x = test.drop({"quality"}, axis=1)
    train_y = train["quality"]
    test_y = test["quality"]

    # https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html

    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    ## Local SQLite for now; later set MLFLOW_TRACKING_URI to your AWS server
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    # To look at your runs afterwards:
    # uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

    ## For the remote server AWS we need to do the setup
    # remote_server_uri = "http://ec2-13-60-40-45.eu-north-1.compute.amazonaws.com:5000/"
    # mlflow.set_tracking_uri(remote_server_uri)

    mlflow.set_experiment("wine-quality-elasticnet")

    with mlflow.start_run():
        # lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=RANDOM_STATE)
        lr.fit(train_x, train_y)

        predicted_qualities = lr.predict(test_x)
        rmse, mae, r2 = eval_metrics(test_y, predicted_qualities)

        print(f"Elasticnet model (alpha={alpha:f}, l1_ratio={l1_ratio:f}):")
        print(f"    RMSE: {rmse}")
        print(f"    MAE: {mae}")
        print(f"    R2: {r2}")

        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("test_size", 0.25)

        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        signature = infer_signature(train_x, lr.predict(train_x))

        if tracking_url_type_store != "file":
            mlflow_sklearn.log_model(
                lr,
                name="model",
                registered_model_name="ElasticnetWineModel",
                signature=signature,
            )
        else:
            mlflow_sklearn.log_model(lr, name="model", signature=signature)


# to log locally on sqlite db:
# $ uv run python src/mlflow_aws_dsproject/app.py
# To browse the local run:
# $ uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
# Then open http://127.0.0.1:5000 in your browser and stop the UI with Ctrl+C when you're done.

# To log to AWS:
# uv run --env-file .env python src/mlflow_aws_dsproject/app.py
