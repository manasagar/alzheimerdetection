import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
models=[]
def merge_random_forests(model1, model2, model3):
    """
    Combines all decision trees from 3 RandomForest models into one.
    Works for both classifier & regressor.
    """
    merged=RandomForestClassifier()
   
    merged.n_estimators = (
        model1.n_estimators + model2.n_estimators + model3.n_estimators
    )
    merged.max_depth = model1.max_depth
    merged.random_state = 42

    # Combine all tree estimators into one list
    merged.estimators_ = (
        model1.estimators_ + model2.estimators_ + model3.estimators_
    )

    # Copy training metadata
    merged.n_features_in_ = model1.n_features_in_
    merged.n_outputs_ = model1.n_outputs_
  
   
    merged.classes_ = model1.classes_
    merged.n_classes_ = model1.n_classes_
    if hasattr(model1, "feature_names_in_"):
        merged.feature_names_in_ = model1.feature_names_in_
       


    print(f"Combined total trees: {len(merged.estimators_)}")

    return merged
def process(df):
    df=df.dropna()
    df = df.iloc[2:].reset_index(drop=True)
    y = df.iloc[:, 2]
    X = df.iloc[:, 3:]
    le = LabelEncoder()
    y = le.fit_transform(y)
    X=X.values
    categorical_cols = [i for i, val in enumerate(X[0]) if isinstance(val, str)]
    numeric_cols = [i for i in range(X.shape[1]) if i not in categorical_cols]
    X_num = X[:, numeric_cols].astype(float)
    X_cat = X[:, categorical_cols].reshape(-1, len(categorical_cols))
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_cat_enc = ohe.fit_transform(X_cat)
    X = np.hstack([X_num, X_cat_enc])
    
    X_train, X_test = X[: int(0.8 * len(X))], X[int(0.8 * len(X)) :]
    y_train, y_test = y[: int(0.8 * len(y))], y[int(0.8 * len(y)) :]
    return X_train, X_test, y_train, y_test
def train(df):
     
     X_train, X_test, y_train, y_test=process(df)
     rf = RandomForestClassifier(
    n_estimators=100,     # number of trees
    max_depth=None,       # allow trees to grow fully
    random_state=42
)
     rf.fit(X_train, y_train)
     y_pred = rf.predict(X_test)
     accuracy = accuracy_score(y_test, y_pred)
     print("Random Forest Model Accuracy:", accuracy)
     models.append(rf)

if __name__ =='__main__':
     
     df=pd.read_csv("dementia/dementia/data/oasis_longitudinal_demographics-8d83e569fa2e2d30.csv")
     n = len(df)
     split1 = int(n * 0.33)
     split2 = int(n * 0.66)

     part1 = df.iloc[:split1]
     part2 = df.iloc[split1:split2]
     part3 = df.iloc[split2:]
     train(part1)
     train(part2)
     train(part3)
     model=merge_random_forests(model1=models[0],model2=models[1],model3=models[2])
     
     joblib.dump(model, "merged_forest_model.joblib")

     
