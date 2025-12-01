import shap
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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
   

df=pd.read_csv("dementia/dementia/data/oasis_longitudinal_demographics-8d83e569fa2e2d30.csv")
X_train, X_test, y_train, y_test=process(df)
model = LogisticRegression(penalty="l2", C=0.1,max_iter=10)
model.fit(X_train, y_train)
#explainer = shap.PermutationExplainer(model.predict_proba, X_train)
#print("manas",X_test[0,:])
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)
# #print(shap_values.values)
for cls in range(shap_values.values.shape[2]):
    print(f"Plotting class {cls}...")

    class_expl = shap.Explanation(
        values=shap_values.values[:, :, cls],
        base_values=shap_values.base_values[:, cls],
        data=shap_values.data,
        feature_names=shap_values.feature_names
    )

    shap.plots.beeswarm(class_expl)
shap.plots.force(shap_values[0])