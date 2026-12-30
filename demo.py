
import os

import gradio as gr
import requests

API = os.getenv("API_URL", "http://127.0.0.1:8000")


def predict(age, income, company_years, total_years,
            department, job_role, marital_status, overtime):

    if age is None or company_years is None or total_years is None:
        return "Please enter all required numeric values."

    if int(age) != age or int(company_years) != company_years:
        return "Age and company years must be whole numbers."

    if int(total_years) != total_years:
        return "Total working years must be a whole number."

    if total_years < company_years:
        return "Total working years cannot be less than years at company."

    try:
        response = requests.post(
            API + "/predict",
            json={
                "Age": int(age),
                "MonthlyIncome": income,
                "YearsAtCompany": int(company_years),
                "TotalWorkingYears": int(total_years),
                "Department": department,
                "JobRole": job_role,
                "MaritalStatus": marital_status,
                "OverTime": overtime
            },
            timeout=15
        )

        response.raise_for_status()

        result = response.json()

        return (
            f"Predicted Attrition: {result['prediction']}\n"
            f"Attrition Probability: "
            f"{result['attrition_probability']:.1%}"
        )

    except requests.RequestException:
        return "Prediction unavailable. Check the input and API connection."


demo = gr.Interface(
    fn=predict,

    inputs=[
        gr.Number(
            label="Age",
            value=25,
            minimum=18
        ),

        gr.Number(
            label="Monthly Income",
            value=3000,
            minimum=0
        ),

        gr.Number(
            label="Years at Company",
            value=2,
            minimum=0
        ),

        gr.Number(
            label="Total Working Years",
            value=3,
            minimum=0
        ),

        gr.Dropdown(
            [
                "Sales",
                "Research & Development",
                "Human Resources"
            ],
            value="Research & Development",
            label="Department"
        ),

        gr.Dropdown(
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
            ],
            value="Research Scientist",
            label="Job Role"
        ),

        gr.Dropdown(
            ["Single", "Married", "Divorced"],
            value="Single",
            label="Marital Status"
        ),

        gr.Dropdown(
            ["Yes", "No"],
            value="Yes",
            label="OverTime"
        )
    ],

    outputs=gr.Textbox(
        label="HR Attrition Prediction",
        lines=3
    ),

    title="HR Employee Attrition Prediction",
    description="Predict employee attrition using Machine Learning."
)


if __name__ == "__main__":
    demo.launch()
