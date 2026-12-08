from pathlib import Path # Handles file and folder paths.

import joblib # Loads the previously trained machine learning model.
import numpy as np # Handles numerical data and creates arrays for predictions.
import pandas as pd # Organizes results into tables and DataFrames.
import shap
import matplotlib.pyplot as plt
import streamlit as st # Creates the interactive web application.
from sklearn.model_selection import train_test_split 

from sklearn.datasets import load_iris # Loads the Iris flower dataset.
from lime.lime_tabular import LimeTabularExplainer # It imports the LIME tabular explainer, which generates explanations for individual predictions using tabular data.

# PROJECT PATHS - This section identifies where your project and trained model are located.

PROJECT_ROOT = Path(__file__).resolve().parents[1] # Path ng projects

#| Code | Explanation |
#|--------|--------|
#| `__file__` | Refers to the current Python file, which is `app.py`\. |
#| `Path(__file__)` | Converts the file location into a Path object. |
#| `.resolve()` | Converts it into an absolute, resolved path. |
#| `.parents[1]` | Goes up two directory levels from the file's location. C:\Users\cgqua\Downloads\KevsAndEricka\mlops_deployment\ai_engineering_portfolio\projects\explainable-iris


MODEL_PATH = PROJECT_ROOT / "models" / "iris_random_forest.joblib" # Path ng model 


#This constructs the full path to your trained model:

#explainable-iris/
#└── models/
#    └── iris_random_forest.joblib

#    Why is this important?

#You don't need to hard-code your entire Windows directory. Your application can locate the model as long as the project folder structure remains consistent.




# PAGE CONFIGURATION, ung naka display sa tab

st.set_page_config(
    page_title="Explainable Iris Classifier",
    page_icon="🌸",
    layout="centered"
)

# LOAD DATASET

iris = load_iris()

X = iris.data # Stores the flower measurements
y = iris.target # Stores the actual species labels.

#Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# CACHED and LOAD MODEL

@st.cache_resource

# Without caching, Streamlit may execute your model-loading function repeatedly whenever the application reruns.

# With caching, Streamlit can reuse the loaded model instead of loading it again unnecessarily.

#Error loading if wala ung model

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )
    
    model_artifact = joblib.load(MODEL_PATH)
    
    return model_artifact

model_artifact = load_model() # Execute the Model

model = model_artifact["model"]
feature_names = model_artifact["feature_names"]
class_names = model_artifact["class_names"]
n_estimators = model_artifact["n_estimators"]
random_state = model_artifact["random_state"]


# CACHED and CREATE LIME EXPLAINER

@st.cache_resource # Caches the LIME explainer so Streamlit can reuse it instead of repeatedly creating a new explainer whenever the application reruns.

def create_lime_explainer():

    return LimeTabularExplainer(
        training_data=X_train,
        feature_names = feature_names,
        class_names = class_names,
        mode="classification",# Random Forest is predicting a species/class rather than a continuous number
        # Input -> Flower measurements -> Random Forest -> Predicted class ->  Virginica 
        # If regression problem, you would choose mode="regression"
        discretize_continuous=True, # continuous numerical measurements, LIME can turn continuous values into ranges/intervals.
        # For example, instead of simply saying: Petal Length = 5.4
        # LIME might create a rule such as: Petal Length > 4.8 or Petal Width > 1.7 
        # and This makes LIME's explanation easier for humans to read.
        # Output: Petal length > 4.8: 0.42, Petal width > 1.6: 0.31 and Sepal width <= 3.0: -0.05
        random_state=42

    )

lime_explainer = create_lime_explainer() # Execute the function



# ============================================================
# CACHED SHAP EXPLAINER
# ============================================================

@st.cache_resource
def create_shap_explainer():

    return shap.TreeExplainer(model)

shap_explainer =  create_shap_explainer()


# TITLE

st.title("🌸 Explainable Iris Classifier")

st.write(
    "Random Forest classification of Iris Flowers "
    "with LIME-based explainability."
)

st.divider() # Line separator in the streamline interface

# MODEL INFORMATION

st.subheader("Model")

st.write("Model: Random Forest Classifier")
st.write(f"Number of Trees: {n_estimators}")
st.write(f"Random State: {random_state}")
st.write("Dataset: Iris")

# USER INPUT - Button Interface

st.subheader("Enter Flower Measurements")

col1, col2 = st.columns(2) # Creates 2 columns for input sepals and input petals

with col1:
    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.1, #Min value to enter
        value=5.1, #Output value naka display when you enter the value
        step=0.1 # Maag increase or decrease ng 0.10 pag increase or decrease ung -/+
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.1,
        value=3.5,
        step=0.1
    )

with col2:
    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.1,
        value=1.4,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.1,
        value=0.2,
        step=0.1
    )

# PREDICTION - Button Variable Input

if st.button("Predict Flower", type="primary"): # Button and The type="primary" parameter gives the button Streamlit's primary button styling.

# This converts the four user inputs into a NumPy array.
    new_flower = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    
    # Prediction

    # Number of the corresponding flower

    prediction = int(
        model.predict(new_flower)[0]
    )

    # Displays all the flower and the probability

    probabilities = model.predict_proba(
        new_flower
    )[0]

    # Actual Name of the corresponding flower
    
    predicted_species = class_names[list(model.classes_).index(prediction)]

    # Prediction Result

    st.divider()

    st.subheader("Prediction Result")

    st.success(f"Predicted Species: {predicted_species}")

    # Prediction Probabilities

    st.subheader("Prediction Probabilities")

    probability_df = pd.DataFrame({
        "Species": class_names,
        "Probability": probabilities
    })

    # Machine learning probabilities are generally represented as decimal values between 0 and 1.
    # Multiplying by 100 converts them into percentages.

    probability_df["Probability"] = (
        probability_df["Probability"] * 100
    )

    st.bar_chart(
        probability_df.set_index("Species")
    )

    # Display the DataFrame

    st.dataframe(
        probability_df,
        hide_index=True
    )

    # LIME EXPLANATION

    st.divider()

    st.subheader("LIME Explanation")

    prediction_index = list(model.classes_).index(prediction)

    lime_explanation = lime_explainer.explain_instance(
        data_row = new_flower[0],
        predict_fn = model.predict_proba, # # You're giving LIME the model's probability prediction function.
        # Instead of only asking - model.predict(sample) which might return Virginica, 
        # I'm only asking model.predict_proba(sample)
        # Setosa      0.01, Versicolor 0.05 and Virginica  0.94
        labels=(prediction_index,), # # This tells LIME which class you want to explain. Explanation
        # Suppose: predicted_class = 2 / 2 = Virginica -- 
        # Then you're saying: "Explain class 2, which is Virginica." 
        # (2,) is a tuple containing one item, (2) is simply the number 2
        num_features=len(feature_names), 
        num_samples=1000
    )

    lime_results = lime_explanation.as_list(
        label=prediction_index
    )

    lime_df = pd.DataFrame(
        lime_results,
        columns=[
            "Feature Rule",
            "Contribution"
        ]
    )

    # Display the DataFrame

    st.dataframe(
        lime_df,
        hide_index=True
    )

    st.info(
        "Positive Contributions support the predicted class, "
        "while negative contributions oppose the predicted class "
        "locally."
    )

    # LIME GRAPH

    figure = lime_explanation.as_pyplot_figure(
        label=prediction_index
    )

    figure.set_size_inches(10,5)

    figure.suptitle(f"LIME Explanation for {predicted_species}")

    st.pyplot(
        figure,
        clear_figure=True
    )


    # ============================================================
    # LOCAL SHAP EXPLANATION
    # ============================================================

    st.divider()

    st.subheader("SHAP Explanation (Local)")

    # Calculate SHAP values for the user's input
    shap_values = shap_explainer.shap_values(new_flower)

    # ------------------------------------------------------------
    # Normalize SHAP output across different SHAP versions
    # ------------------------------------------------------------

    if isinstance(shap_values, list):

        # Older SHAP format:
        # One array per class

        local_shap_values = np.asarray(
            shap_values[prediction_index]
        )[0]

    else:

        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:
            
            # Newer SHAP format:
            # samples x features x classes

            local_shap_values = shap_array[
                0, :, prediction_index
            ]

        elif shap_array.ndim == 2:

            # Single-output format:
            # samples x features

            local_shap_values = shap_array[0]

        else:

            raise ValueError(
                f"Unexpected SHAP Output shape: "
                f"{shap_array.shape}"
            )

    # ------------------------------------------------------------
    # Get SHAP base value for the predicted class
    # ------------------------------------------------------------

    expected_values = shap_explainer.expected_value

    if isinstance(expected_values, (list, tuple)):

        selected_base_value = expected_values[
            prediction_index
        ]

    else:

        expected_array = np.asarray(expected_values)

        if expected_array.ndim == 0:

            selected_base_value = expected_array.item()

        elif expected_array.size == 1:

            selected_base_value = expected_array.reshape(-1)[0]

        else:

            selected_base_value = expected_array.reshape(-1)[
                prediction_index
            ]

    selected_base_value = float(selected_base_value)

    # ------------------------------------------------------------
    # Display SHAP Feature Contribution
    # -----------------------------------------------------------

    local_shap_df = pd.DataFrame({

        "Feature": feature_names,

        "Input Value": new_flower[0],

        "SHAP Value": local_shap_values
    })

    local_shap_df["Absolute SHAP"] = (
        local_shap_df["SHAP Value"].abs()
    )

    local_shap_df = local_shap_df.sort_values(
        by="Absolute SHAP",
        ascending=False
    )

    st.write("Feature Contributions:")

    st.dataframe(
        local_shap_df[
            ["Feature", "Input Value", "SHAP Value"]
        ],
        hide_index=True
    )

    # ------------------------------------------------------------
    # Generate Dynamic SHAP Waterfall Plot
    # ------------------------------------------------------------

    shap_explanation = shap.Explanation(

        values=local_shap_values,

        base_values=selected_base_value,

        data=new_flower[0],

        feature_names=feature_names
    )

    st.write("SHAP Waterfall Plot:")

    shap_figure = plt.figure(figsize=(10, 6))

    shap.plots.waterfall(
        shap_explanation,
        max_display=len(feature_names),
        show=False
    )

    st.pyplot(
        plt.gcf(),
        clear_figure=True
    )

    plt.close(shap_figure)







# FEATURE IMPORTANCE

st.divider()

st.subheader("Global Feature Importance")

importance_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }   
).sort_values(
    by="Importance",
    ascending=False
)

# Display the DataFrame

st.dataframe(
    importance_df,
    hide_index=True
)


# ============================================================
# GLOBAL SHAP BEESWARM EXPLANATIONS
# ============================================================

st.divider()

st.subheader("Global SHAP Explainability")

st.write(
    "These visualizations show how the features influence ",
    "the model's predictions across the Iris dataset"
)

figures_dir = PROJECT_ROOT / "reports" / "figures"

# Display one global SHAP beeswarm plot per Iris class

for class_name in class_names:

    shap_image_path = (
        figures_dir / 
        f"GLOBAL_SHAP_Beeswarm_{class_name}.png"
    )

    if shap_image_path.exists():

        st.markdown(
            f"### Global SHAP - {class_name.title()}"
        )

        st.image(
            str(shap_image_path),
            caption=f"Global SHAP Beeswarm -  {class_name.title()}",
            width="stretch"
        )

    else:

        st.warning(
            f"SHAP visualization not found: "
            f"{shap_image_path.name}"
        )
        