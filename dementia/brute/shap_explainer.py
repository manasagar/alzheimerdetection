import shap
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
import joblib
import itertools
import math
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

def manual_force_plot(base_value, shap_values, feature_values, feature_names=None):
    shap_values = np.array(shap_values)
    feature_values = np.array(feature_values)

    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(len(shap_values))]

    # Sort features by absolute impact
    order = np.argsort(-np.abs(shap_values))
    shap_values = shap_values[order]
    feature_values = feature_values[order]
    feature_names = np.array(feature_names)[order]

    positives = shap_values[shap_values > 0]
    negatives = shap_values[shap_values < 0]

    # Compute final model output
    prediction = base_value + shap_values.sum()

    # Prepare plotting
    fig, ax = plt.subplots(figsize=(12, 3))

    # Cumulative sum positions
    cumulative = base_value
    for value, name in zip(shap_values, feature_names):
        color = "red" if value > 0 else "blue"
        ax.barh(0, value, left=cumulative, color=color, alpha=0.6)
        ax.text(cumulative + value / 2, 0, name, ha="center", va="center")
        cumulative += value

    # Draw base value and final prediction
    ax.axvline(base_value, color="black", linestyle="--", label="Base Value")
    ax.axvline(prediction, color="green", linestyle="--", label="Prediction")

    ax.set_yticks([])
    ax.set_title("Manual SHAP Force Plot")
    ax.legend(loc="upper left")

    plt.show()

def shap_values_brute(model, x, X_train):
    """
    model: trained model with predict() method
    x: single sample as 1D numpy array
    X_train: training data (needed to marginalize missing features)
    """
    n_features = x.shape[0]
    phi = np.zeros(n_features)
    
    # Compute baseline prediction (expected value)
    f_null = model.predict(X_train).mean()
    
    for i in range(n_features):
        # all subsets of features excluding i
        subsets = [list(s) for k in range(n_features) for s in itertools.combinations([j for j in range(n_features) if j != i], k)]
        
        for S in subsets:
            S_with_i = S + [i]
            # Create samples with only subset features
            x_S = np.zeros_like(x)
            x_S[S] = x[S]
            f_S = model.predict([x_S])[0]
            
            x_Si = np.zeros_like(x)
            x_Si[S_with_i] = x[S_with_i]
            f_Si = model.predict([x_Si])[0]
            
            # Weight according to Shapley formula
            weight = math.factorial(len(S)) * math.factorial(n_features - len(S) - 1) / math.factorial(n_features)
            phi[i] += weight * (f_Si - f_S)
            
    return phi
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
model=joblib.load("merged_forest_model.joblib")
X_train, X_test, y_train, y_test=process(df)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
explainer=shap.TreeExplainer(model)
explanation=explainer(X_test)
shap_value=explanation.values
base_values = explanation.base_values
data_values = explanation.data
sample_index = 0  # select sample i

i = 1 # sample index
print(y_pred,y_test)
base_value = explanation.base_values[0]       # expected value
shap_values = explanation.values[0][i]        # SHAP values (impact per feature)
feature_values = explanation.data[i]          # original feature values
feature_names = df.columns[3:]                # your feature names

for name, value, phi in zip(feature_names, feature_values, shap_values):
    print(f"{name:25s}  value={value:8.3f}   shap impact={phi:+.5f}")
#shap.initjs()  # for Jupyter, but safe to run anywhere
# shap.force_plot(
#     base_values[0],       # baseline (expected prediction)
#     shap_value[0],       # SHAP values for sample 0
#     data_values[0],      
#      matplotlib=True   # <---  # original feature values
# )
#   shap.plots.force(explainer.expected_value,shap_value)


# print(len(shap_value))
# shap.summary_plot(shap_value,X_test)


#print(shap_values_brute(model,X_train[0],X_test))
#print("Random Forest Model Accuracy:", accuracy)
