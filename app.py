import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st

from ai_assistant import ask_about_data, get_dataset_overview

# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Universal AI Data Analyst", page_icon="📊", layout="wide"
)

st.title("🌐 Universal AI Data Analyst")

st.write(
    "Upload structured data from any domain and use AI "
    "to analyse, compare, explore and visualise it."
)


# ==================================================
# 2. DISPLAY AI ANSWERS AND CHARTS
# ==================================================


def display_ai_message(message):

    answer = message.get("content", "")

    if answer:

        st.markdown(answer)

    charts = message.get("charts", [])

    for chart in charts:

        chart_data = pd.DataFrame(chart.get("data", []))

        if chart_data.empty:

            st.warning("No data was returned for this chart.")

            continue

        required = {"category", "value"}

        if not required.issubset(chart_data.columns):

            st.warning("Chart data is missing required fields.")

            continue

        chart_data["value"] = pd.to_numeric(chart_data["value"], errors="coerce")

        chart_data = chart_data.dropna(subset=["value"])

        if chart_data.empty:
            continue

        chart_type = chart.get("chart_type")

        title = chart.get("title", "Dataset Visualisation")

        category_label = chart.get("category_column", "Category")

        value_label = chart.get("value_column", "Value")

        # ------------------------------------------
        # BAR CHART
        # ------------------------------------------

        if chart_type == "bar":

            fig = px.bar(
                chart_data,
                x="category",
                y="value",
                title=title,
                text_auto=True,
                labels={"category": category_label, "value": value_label},
            )

        # ------------------------------------------
        # PIE CHART
        # ------------------------------------------

        elif chart_type == "pie":

            if (chart_data["value"] < 0).any():

                st.warning(
                    "Pie charts cannot display negative values. "
                    "Please request a bar chart instead."
                )

                continue

            if chart_data["value"].sum() <= 0:

                st.warning("Pie chart requires a positive total.")

                continue

            fig = px.pie(
                chart_data, names="category", values="value", title=title, hole=0.35
            )

            fig.update_traces(textposition="inside", textinfo="percent+label")

        # ------------------------------------------
        # LINE CHART
        # ------------------------------------------

        elif chart_type == "line":

            fig = px.line(
                chart_data,
                x="category",
                y="value",
                title=title,
                markers=True,
                labels={"category": category_label, "value": value_label},
            )

        else:

            st.warning(f"Unsupported chart type: {chart_type}")

            continue

        # Display chart

        st.plotly_chart(fig, width="stretch")

        st.caption(
            f"Visualisation: {chart_type.title()} | "
            f"Category: {category_label} | "
            f"Measure: {value_label}"
        )


# ==================================================
# 3. DATA FILE UPLOAD
# ==================================================

st.divider()

st.subheader("Upload Your Dataset")

st.write("Supported formats: Excel (.xlsx) and CSV (.csv).")

uploaded_file = st.file_uploader("Choose your dataset", type=["xlsx", "csv"])


if uploaded_file is None:

    st.info("Upload a dataset to start your analysis.")

    st.stop()


# ==================================================
# 4. READ UPLOADED DATA
# ==================================================

try:

    if uploaded_file.name.lower().endswith(".csv"):

        df = pd.read_csv(uploaded_file)

    else:

        # Reads the first worksheet of the Excel file
        df = pd.read_excel(uploaded_file)


except Exception as error:

    st.error(f"Unable to read the uploaded file: {error}")

    st.stop()


if df.empty:

    st.warning("The uploaded dataset is empty.")

    st.stop()


# Remove completely empty rows and columns

df = df.dropna(how="all").dropna(axis=1, how="all")


if df.empty:

    st.warning("The uploaded dataset contains no usable records.")

    st.stop()


st.success(f"Successfully loaded: {uploaded_file.name}")

st.caption("For Excel files, this version reads the first worksheet.")


# ==================================================
# 5. IDENTIFY DATASET
# ==================================================

dataset_id = hashlib.sha256(uploaded_file.getvalue()).hexdigest()


# Reset conversation when a different dataset is uploaded

if st.session_state.get("active_dataset_id") != dataset_id:

    st.session_state["active_dataset_id"] = dataset_id

    st.session_state["chat_history"] = []


if "chat_history" not in st.session_state:

    st.session_state["chat_history"] = []


# ==================================================
# 6. UNIVERSAL DATASET PROFILE
# ==================================================

profile = get_dataset_overview(df)

st.divider()

st.subheader("Dataset Overview")


# Dynamic metrics - independent of data domain

metric1, metric2, metric3, metric4 = st.columns(4)


metric1.metric("Total Records", f"{profile['total_rows']:,}")

metric2.metric("Total Columns", f"{profile['total_columns']:,}")

metric3.metric("Missing Values", f"{profile['total_missing_cells']:,}")

metric4.metric("Duplicate Rows", f"{profile['duplicate_rows']:,}")


# ==================================================
# 7. AUTOMATIC DATA TYPE IDENTIFICATION
# ==================================================

st.subheader("Automatically Identified Data Types")


type1, type2, type3 = st.columns(3)


type1.metric("Numerical Columns", len(profile["numeric_columns"]))

type2.metric("Categorical Columns", len(profile["categorical_columns"]))

type3.metric("Date / Time Columns", len(profile["date_columns"]))


st.caption(
    "Column types are inferred automatically and may require "
    "correction for unusual formats or identifiers."
)


# ==================================================
# 8. COLUMN PROFILE
# ==================================================

st.subheader("Column Information")


column_profiles = pd.DataFrame(profile["column_profiles"])


st.dataframe(column_profiles, width="stretch", hide_index=True)


# ==================================================
# 9. DATA PREVIEW
# ==================================================

st.subheader("Dataset Preview")


st.dataframe(df, width="stretch")


# ==================================================
# 10. NUMERICAL DATA SUMMARY
# ==================================================

st.subheader("Numerical Data Summary")


numeric_columns = profile["numeric_columns"]


if numeric_columns:

    numeric_data = df[numeric_columns].apply(pd.to_numeric, errors="coerce")

    numeric_summary = numeric_data.describe().transpose()

    st.dataframe(numeric_summary, width="stretch")

else:

    st.info("No numerical columns were identified in this dataset.")


# ==================================================
# 11. AI BUSINESS DATA ANALYST
# ==================================================

st.divider()

st.subheader("🤖 Ask Your Universal AI Data Analyst")

st.write(
    "Ask questions about your dataset in normal English. "
    "The AI agent can analyse columns, compare categories, "
    "calculate statistics, detect relationships and create charts."
)


# ==================================================
# 12. DISPLAY CONVERSATION HISTORY
# ==================================================

for message in st.session_state["chat_history"]:

    with st.chat_message(message["role"]):

        if message["role"] == "assistant":

            display_ai_message(message)

        else:

            st.markdown(message["content"])


# ==================================================
# 13. QUESTION INPUT
# ==================================================

with st.form("universal_ai_question_form", clear_on_submit=True):

    question = st.text_input(
        "Ask a question about your data",
        placeholder=("Which category has the highest value?"),
    )

    submitted = st.form_submit_button("Analyse Dataset", type="primary")


# ==================================================
# 14. CLEAR CONVERSATION
# ==================================================

if st.button("Clear conversation"):

    st.session_state["chat_history"] = []

    st.rerun()


# ==================================================
# 15. PROCESS QUESTION USING AI AGENT
# ==================================================

if submitted:

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("AI Agent is analysing your dataset..."):

                # Send question, dataset and history to AI

                agent_result = ask_about_data(
                    question, df, st.session_state["chat_history"]
                )

            # ------------------------------------------
            # EXTRACT AI ANSWER AND CHARTS
            # ------------------------------------------

            if isinstance(agent_result, dict):

                answer = agent_result.get("answer", "Analysis completed.")

                generated_charts = agent_result.get("charts", [])

            else:

                answer = str(agent_result)

                generated_charts = []

            # ------------------------------------------
            # SAVE USER MESSAGE
            # ------------------------------------------

            st.session_state["chat_history"].append(
                {"role": "user", "content": question}
            )

            # ------------------------------------------
            # SAVE AI RESPONSE
            # ------------------------------------------

            st.session_state["chat_history"].append(
                {"role": "assistant", "content": answer, "charts": generated_charts}
            )

            # Refresh the dashboard

            st.rerun()

        except Exception as error:

            st.error(f"Analysis failed: {error}")
