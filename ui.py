
import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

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
        try:
            with st.spinner("Predicting employee attrition..."):

                response = requests.post(
                    API + "/predict",
                    json={
                        "Age": age,
                        "MonthlyIncome": income,
                        "YearsAtCompany": company_years,
                        "TotalWorkingYears": total_years,
                        "Department": department,
                        "JobRole": job_role,
                        "MaritalStatus": marital_status,
                        "OverTime": overtime
                    },
                    timeout=15
                )

                response.raise_for_status()

                st.session_state["prediction"] = response.json()

        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 405:
                st.error(
                    "The configured API_URL does not serve the prediction "
                    "API. Set it to the FastAPI backend URL, not the "
                    "Streamlit frontend URL."
                )
            else:
                st.error(
                    f"Prediction unavailable. Check API connection. {e}"
                )

        except requests.RequestException as e:
            st.error(
                f"Prediction unavailable. Check API connection. {e}"
            )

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
