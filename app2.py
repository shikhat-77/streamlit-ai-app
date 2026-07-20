import streamlit as st
import pandas as pd
import numpy as np
from google import genai

st.title("Streamlit + Gemini AI Data Analyzer")

# --- 1. Get Google API Key safely ---
api_key = st.sidebar.text_input("Enter Google Gemini API Key", type="password")

# --- 2. Interactive Inputs & Data Generation ---
num_points = st.slider("Select number of data points", 10, 100, 50)

chart_data = pd.DataFrame(
    np.random.randn(num_points, 2),
    columns=['Metric A', 'Metric B']
)

# Render Chart
st.subheader("Generated Data Chart")
st.line_chart(chart_data)

# Show raw data preview
with st.expander("View Raw Data Table"):
    st.dataframe(chart_data)

# --- 3. Integrate LLM to Summarize Data ---
st.divider()
st.subheader("AI Insights")

if st.button("Generate AI Summary"):
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar to proceed.")
    else:
        with st.spinner("Analyzing data with Gemini..."):
            try:
                # Calculate quick statistical summaries of the data
                stats_summary = chart_data.describe().to_string()

                # Build the prompt for the AI
                prompt = f"""
                You are a data analyst. Analyze the following data summary and provide 
                a brief 3-bullet point executive insight about the distribution, 
                averages, and key metrics.

                Data Statistics:
                {stats_summary}
                """

                # Call the Gemini API
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model="gemini-3.5-flash",
                    contents=prompt,
                )

                # Display AI Output
                st.success("Summary Generated!")
                st.write(response.text)

            except Exception as e:
                st.error(f"Error calling Gemini API: {e}")