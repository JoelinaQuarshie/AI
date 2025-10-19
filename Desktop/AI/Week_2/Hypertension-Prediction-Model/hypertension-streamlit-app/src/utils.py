def load_data(filepath):
    import pandas as pd
    data = pd.read_csv(filepath)
    return data

def display_results(results):
    import streamlit as st
    st.write("### Prediction Results")
    st.dataframe(results)