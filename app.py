
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="HR Employee Attrition Prediction",
    page_icon="👨‍💼",
    layout="wide"
)

st.title("👨‍💼 HR Employee Attrition Prediction")
st.write("Predict employee attrition using Machine Learning.")

# --------------------------------
# 2. Load Dataset and Train Model
# --------------------------------

@st.cache_resource
def train_model():

    df = pd.read_csv(
        "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    )

    # Remove unnecessary columns
    df = df.drop(
        columns=[
            "EmployeeNumber",
            "EmployeeCount",
            "Over18",
            "StandardHours"
        ],
        errors="ignore"
    )

    # Separate features and target
    X = df.drop("Attrition", axis=1)
    y = df["Attrition"].map({
        "Yes": 1,
        "No": 0
    })

    # Identify numerical and categorical columns
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Numerical preprocessing
    numeric_transformer = Pipeline(steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    # Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                numeric_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    # Create Random Forest Classifier
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )
        )
    ])

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    return (
        model,
        df,
        X,
        y_test,
        y_pred,
        accuracy,
        precision,
        recall,
        f1,
        cm,
        numeric_features,
        categorical_features
    )


# --------------------------------
# 3. Train Model
# --------------------------------

try:

    (
        model,
        df,
        X,
        y_test,
        y_pred,
        accuracy,
        precision,
        recall,
        f1,
        cm,
        numeric_features,
        categorical_features
    ) = train_model()

except Exception as e:

    st.error(f"Error: {e}")
    st.stop()


st.success("Machine Learning Model Trained Successfully!")

# --------------------------------
# 4. Sidebar Navigation
# --------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Dataset",
        "Data Visualization",
        "Model Performance",
        "Predict Attrition"
    ]
)


# --------------------------------
# 5. Home Page
# --------------------------------

if page == "Home":

    st.subheader("Welcome to HR Employee Attrition Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Employees",
        len(df)
    )

    col2.metric(
        "Employees Left",
        int((df["Attrition"] == "Yes").sum())
    )

    col3.metric(
        "Attrition Rate",
        f"{(df['Attrition'] == 'Yes').mean() * 100:.2f}%"
    )

    st.write("### About This Project")

    st.write("""
    This project uses Machine Learning to predict
    whether an employee is likely to leave an organization.

    **Algorithm:** Random Forest Classifier

    **Input:** Employee information such as age,
    department, job role, monthly income, overtime,
    job satisfaction and work experience.

    **Output:** Attrition prediction (Yes or No).
    """)

    st.info(
        "This model is for educational analysis, "
        "not for making employment decisions about individuals."
    )


# --------------------------------
# 6. Dataset Page
# --------------------------------

elif page == "Dataset":

    st.subheader("HR Employee Dataset")

    st.write("First 10 rows")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write("Dataset Shape")
        st.write(df.shape)

    with col2:

        st.write("Missing Values")
        st.write(df.isnull().sum())

    st.write("### Dataset Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# --------------------------------
# 7. Data Visualization
# --------------------------------

elif page == "Data Visualization":

    st.subheader("Employee Attrition Analysis")

    # Attrition distribution
    st.write("### Attrition Distribution")

    attrition_count = df["Attrition"].value_counts()

    fig, ax = plt.subplots()

    ax.bar(
        attrition_count.index,
        attrition_count.values
    )

    ax.set_xlabel("Attrition")
    ax.set_ylabel("Number of Employees")
    ax.set_title("Employee Attrition Distribution")

    st.pyplot(fig)
    plt.close(fig)

    # Department analysis
    st.write("### Department-wise Attrition")

    department_data = pd.crosstab(
        df["Department"],
        df["Attrition"]
    )

    st.bar_chart(department_data)

    # Age distribution
    st.write("### Employee Age Distribution")

    fig, ax = plt.subplots()

    ax.hist(
        df["Age"],
        bins=15
    )

    ax.set_xlabel("Age")
    ax.set_ylabel("Number of Employees")
    ax.set_title("Age Distribution")

    st.pyplot(fig)
    plt.close(fig)

    # Overtime analysis
    st.write("### Overtime vs Attrition")

    overtime_data = pd.crosstab(
        df["OverTime"],
        df["Attrition"]
    )

    st.bar_chart(overtime_data)


# --------------------------------
# 8. Model Performance
# --------------------------------

elif page == "Model Performance":

    st.subheader("Model Evaluation")

    col1, col2 = st.columns(2)

    col3, col4 = st.columns(2)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%"
    )

    # Confusion matrix
    st.write("### Confusion Matrix")

    fig, ax = plt.subplots()

    ax.imshow(cm)

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["No", "Yes"])
    ax.set_yticklabels(["No", "Yes"])

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    st.pyplot(fig)
    plt.close(fig)

    # Classification report
    st.write("### Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Attrition", "Attrition"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )


# --------------------------------
# 9. Prediction Page
# --------------------------------

elif page == "Predict Attrition":

    st.subheader("Employee Attrition Prediction")

    st.write(
        "Enter employee details to demonstrate "
        "the model's prediction."
    )

    with st.form("prediction_form"):

        input_data = {}

        col1, col2 = st.columns(2)

        # Numerical inputs
        with col1:

            st.write("### Numerical Information")

            for feature in numeric_features:

                median_value = X[feature].median()

                if pd.isna(median_value):
                    median_value = 0

                input_data[feature] = st.number_input(
                    feature,
                    value=float(median_value),
                    step=1.0
                )

        # Categorical inputs
        with col2:

            st.write("### Categorical Information")

            for feature in categorical_features:

                options = sorted(
                    X[feature].dropna().unique().tolist()
                )

                if len(options) > 0:

                    input_data[feature] = st.selectbox(
                        feature,
                        options
                    )

                else:

                    input_data[feature] = "Unknown"

        submit = st.form_submit_button(
            "Predict Attrition",
            use_container_width=True
        )

    if submit:

        new_employee = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        prediction = model.predict(new_employee)[0]

        probability = model.predict_proba(
            new_employee
        )[0][1]

        st.write("### Prediction Result")

        if prediction == 1:

            st.warning(
                "Model prediction: Attrition = Yes"
            )

        else:

            st.success(
                "Model prediction: Attrition = No"
            )

        st.metric(
            "Model-estimated attrition probability",
            f"{probability * 100:.2f}%"
        )

        st.caption(
            "This is an experimental model estimate, "
            "not a reliable assessment of an individual employee."
        )


# --------------------------------
# 10. Footer
# --------------------------------

st.divider()

st.caption(
    "HR Employee Attrition Prediction | "
    "Machine Learning using Random Forest"
)
