from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).with_name("hr-attrition.joblib")


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run train.py first."
        )

    return joblib.load(MODEL_PATH)


st.set_page_config(
    page_title="HR Employee Attrition",
    page_icon="👨‍💼",
    layout="centered"
)

st.title("HR Employee Attrition Prediction")
st.write("Predict employee attrition using Machine Learning.")

st.divider()

with st.form("predict"):

    st.subheader("Employee Information")

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=25
    )

    income = st.number_input(
        "Monthly Income",
        min_value=0.0,
        value=3000.0
    )

    company_years = st.number_input(
        "Years at Company",
        min_value=0,
        value=2
    )

    total_years = st.number_input(
        "Total Working Years",
        min_value=0,
        value=3
    )

    department = st.selectbox(
        "Department",
        [
            "Sales",
            "Research & Development",
            "Human Resources"
        ]
    )

    job_role = st.selectbox(
        "Job Role",
        [
            "Sales Executive",
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Manager",
            "Sales Representative",
            "Research Director",
            "Human Resources"
        ]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )

    overtime = st.selectbox(
        "OverTime",
        ["Yes", "No"]
    )

    submitted = st.form_submit_button("Predict Attrition")

if submitted:

    st.session_state.pop("prediction", None)

    if total_years < company_years:
        st.error(
            "Total working years cannot be less than years at company."
        )

    else:
        with st.spinner("Predicting employee attrition..."):
            model = load_model()
            employee = pd.DataFrame([{
                "Age": age,
                "MonthlyIncome": income,
                "YearsAtCompany": company_years,
                "TotalWorkingYears": total_years,
                "Department": department,
                "JobRole": job_role,
                "MaritalStatus": marital_status,
                "OverTime": overtime
            }])
            classes = list(model.classes_)
            probability = model.predict_proba(employee)[0, classes.index(1)]
            prediction = model.predict(employee)[0]

            st.session_state["prediction"] = {
                "prediction": "Yes" if prediction == 1 else "No",
                "attrition_probability": float(probability)
            }

if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    st.divider()

    st.subheader("Prediction Result")

    probability = result["attrition_probability"]

    st.metric(
        "Estimated Attrition Probability",
        f"{probability:.1%}"
    )

    st.progress(probability)

    if result["prediction"] == "Yes":
        st.warning("Model predicts: Attrition = Yes")
    else:
        st.success("Model predicts: Attrition = No")

    st.caption(
        "Educational ML model. Predictions are estimates, "
        "not conclusions about an employee's intentions."
    )
