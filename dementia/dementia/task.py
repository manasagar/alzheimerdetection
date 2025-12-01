"""dementia: A Flower / sklearn app."""
import pandas as pd
import numpy as np
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
fds = None  # Cache FederatedDataset
global_data=None
def load_partition(partition_id: int, num_partitions: int):
    global global_data

    if global_data is None:
        csv_path = "dementia/data/oasis_longitudinal_demographics-8d83e569fa2e2d30.csv"
        df = pd.read_csv(csv_path)
        df = df.dropna()
        # Remove first two rows
        df = df.iloc[2:].reset_index(drop=True)

        # Target = 3rd column (Diagnosis)
        y = df.iloc[:, 2]
        X = df.iloc[:, 3:]

        # Convert target to numbers
        le = LabelEncoder()
        y = le.fit_transform(y)
        X=X.values
        categorical_cols = [ 2,3]
        numeric_cols = [0,1, 4, 5, 6, 7, 8, 9, 10, 11]
        X_num = X[:, numeric_cols].astype(float)
        X_cat = X[:, categorical_cols].reshape(-1, len(categorical_cols))
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        X_cat_enc = ohe.fit_transform(X_cat)
        X = np.hstack([X_num, X_cat_enc])
        # Replace missing numbers with mean
      #  X.fillna(X.mean(), inplace=True)

        global_data = (X, y)

    X, y = global_data

    # ✅ IID partitioning manually
    partition_size = len(X) // num_partitions
    start = partition_id * partition_size
    end = (partition_id + 1) * partition_size if partition_id < num_partitions - 1 else len(X)

    return X[start:end], y[start:end]

def load_data(partition_id: int, num_partitions: int):
    """Load partition MNIST data."""
    # Only initialize `FederatedDataset` once
    # global fds
    # if fds is None:
    #     partitioner = IidPartitioner(num_partitions=num_partitions)
    #     fds = FederatedDataset(
    #         dataset="dementia/data/oasis_longitudinal_demographics-8d83e569fa2e2d30.csv",
    #         partitioners={"train": partitioner},
    #     )
    X,y=load_partition(partition_id,num_partitions)
    # dataset = fds.load_partition(partition_id, "train").with_format("numpy")
    #data=np.array(dataset)
   
    
    #1,0,M,R,87,14,2,27,0,1987,0.696,0.883
    #one_enc=OneHotEncoder()
    # categorical_cols = [ 2,3]
    # numeric_cols = [0,1, 4, 5, 6, 7, 8, 9, 10, 11]
    #categorical_cols = [i for i, val in enumerate(X[0]) if isinstance(val, str)]


# Split numeric and categorical
    # X_num = X[:, numeric_cols].astype(float)
    # X_cat = X[:, categorical_cols].reshape(-1, len(categorical_cols))

# One-hot encode categorical
    # ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    # X_cat_enc = ohe.fit_transform(X_cat)


    # X = np.hstack([X_num, X_cat_enc])
   # y = label_enc.fit_transform(y)

   # X, y = dataset["image"].reshape((len(dataset), -1)), dataset["label"]

    # Split the on edge data: 80% train, 20% test
    X_train, X_test = X[: int(0.8 * len(X))], X[int(0.8 * len(X)) :]
    y_train, y_test = y[: int(0.8 * len(y))], y[int(0.8 * len(y)) :]

    return X_train, X_test, y_train, y_test


def get_model(penalty: str, local_epochs: int):

    return LogisticRegression(
        penalty=penalty,
        max_iter=local_epochs,
        warm_start=True,
    )
    


# def get_model_params(model):
#     if model.fit_intercept:
#         params = [
#             model.coef_,
#             model.intercept_,
#         ]
#     else:
#         params = [model.coef_]
#     return params


# def set_model_params(model, params):
#     model.coef_ = params[0]
#     if model.fit_intercept:
#         model.intercept_ = params[1]
#     return model


# def set_initial_params(model):
#     n_classes = 10  # MNIST has 10 classes
#     n_features = 784  # Number of features in dataset
#     model.classes_ = np.array([i for i in range(10)])

#     model.coef_ = np.zeros((n_classes, n_features))
#     if model.fit_intercept:
#         model.intercept_ = np.zeros((n_classes,))
def get_model_params(model):
    if hasattr(model, "coef_"):
        if hasattr(model, "intercept_"):
            return [model.coef_, model.intercept_]
        return [model.coef_]
    return []


def set_model_params(model, params):
    # If params empty (server round 0), do nothing
    if len(params) == 0:
        return model

    if hasattr(model, "coef_") and len(params) > 0:
        model.coef_ = params[0]
    if hasattr(model, "intercept_") and len(params) > 1:
        model.intercept_ = params[1]
    return model


def set_initial_params(model):
    pass  # No-op SAFE fix ✅
