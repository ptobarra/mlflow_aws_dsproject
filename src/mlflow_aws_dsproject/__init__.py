"""MLflow on AWS: ElasticNet wine-quality training pipeline.

Trains a scikit-learn ElasticNet regressor on the Wine Quality (red) dataset and
logs parameters, metrics, model signature and artifacts to MLflow. The run goes to
a local SQLite store by default, or to a remote tracking server on AWS EC2 (with
S3 artifact storage) when ``MLFLOW_TRACKING_URI`` is set. Each model is registered
as ``ElasticnetWineModel``.
"""
