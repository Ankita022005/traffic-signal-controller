import streamlit as st
from symptom_checker import get_medical_advice

st.set_page_config(page_title="AI Health Chatbot", page_icon="??")

st.title("?? AI Health & Symptom Checker")
st.write("Enter your symptoms below to get instant AI health guidance.")

user_input = st.text_input("Describe your symptoms:")

if st.button("Check Symptoms"):
    if user_input.strip():
        with st.spinner("Analyzing symptoms with AI..."):
            result = get_medical_advice(user_input)
            st.markdown("### ?? AI Recommendation")
            st.write(result)
    else:
        st.warning("Please write your symptoms above.")
