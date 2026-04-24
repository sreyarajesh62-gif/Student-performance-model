import streamlit as st
import pandas as pd
import joblib

# 1. Page Styling
st.set_page_config(page_title="Student Performance Predictor", layout="centered")
st.title("🎓 Student Performance Prediction")
st.write("Enter student details to predict the Performance Index.")

try:
    # 2. Load the trained model
    # Ensure this file is saved in the same folder where you run this app
    model = joblib.load('student_model.pkl')

    # 3. Create a Layout for User Input
    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    with col1:
        hours = st.number_input("Hours Studied", min_value=0, max_value=24, value=5)
    with col2:
        scores = st.number_input("Previous Scores", min_value=0, max_value=100, value=70)
    with col3:
        activities = st.selectbox("Extracurricular Activities", ["Yes", "No"])
    with col4:
        sleep = st.number_input("Sleep Hours", min_value=0, max_value=24, value=7)

    # 4. Create a 'Predict' button
    if st.button("Predict Performance"):
        # Map categorical input to match your model training (0 for No, 1 for Yes)
        activities_val = 1 if activities == "Yes" else 0

        user_input = pd.DataFrame([[hours, scores, sleep, activities_val]],
                                  columns=['Hours Studied', 'Previous Scores',
                                           'Sleep Hours', 'Extracurricular Activities_Yes'])

        # Get prediction
        prediction = model.predict(user_input)

        # 5. Display Result
        st.divider()
        st.subheader("Predicted Performance Index")
        st.write(f"### The predicted score is: **{prediction[0]:.2f}**")

        st.write("Input Features:")
        st.dataframe(user_input)

except Exception as e:
    st.error(f"An error occurred: {e}. Please ensure the model file exists.")
