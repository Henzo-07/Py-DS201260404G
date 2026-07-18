import streamlit as st
import pandas as pd
import joblib  # or 'import pickle' depending on how you saved your model
import numpy as np


# 1. Page Configuration
st.set_page_config(
    page_title="Customer Segmentation ",
    page_icon=r"demographic small_logo.png",
    layout="centered"
)

# 2. Load Your Model safely
@st.cache_resource
def load_my_model():
    # Replace 'model.pkl' with your actual model file name
    try:
        model = joblib.load("Clustering_model.pki")
        return model
    except FileNotFoundError:
        st.error("Model file 'model.pkl' not found. Please ensure it's in the directory.")
        return None

model = load_my_model()

# 3. App Title and Description
# To restructure an image 

st.markdown("=" * 88)
st.image(r"demographic_big_logo.png", width = 89) 
st.title("Customer Segmentation")
st.markdown("""
This app allows you to classifiy customer buying behaviour into groups. With the use for the following factor to consider which category each user fall into.
""")
st.markdown("=" * 88)

st.subheader("Kindly click on the arrow on your left hand side to select the features.")

# 4. Sidebar for User Inputs
st.sidebar.header("Input Parameters")

# Dynamic metric inputs
unit_price = st.sidebar.number_input("Unit Price ($)", min_value=300.0, value=300.0, step=100.0)
quantity_sold = st.sidebar.number_input("Quantity Sold", min_value=1, value=5, step=1)


# 5. Process Inputs into a DataFrame
# Note: Ensure the column names and order exactly match your model's training data
input_data = pd.DataFrame([{
    "Unit_Price": unit_price,
    "Quantity_Sold": quantity_sold
}])

# 6. Main Layout Panels
col1, col2 = st.columns([1, 1])

# with col1:
#     st.subheader("Entered Metrics Summary")
#     # Displaying the structured data nicely
#     st.dataframe(input_data, use_container_width=True)


st.subheader(" Model Prediction Target")
    
if model is not None:
        # If your model needs preprocessing (like One-Hot Encoding for Feature B), 
        # apply it here before calling predict.
        
    if st.button("Run Prediction", type="primary"):
        try:
            # Example prediction step (adjust if your model requires numpy arrays)
            prediction = model.predict(input_data)
            
            # Highlighted metrics callout
            st.success("Prediction calculated successfully!")
            st.metric(label="Predicted Outcome", value=f"{prediction[0]:,.2f}")
            
            if prediction[0] == 0:
                st.subheader("High Customer Buying Behaviour")
                st.write("This customer falls under the first Group..")
            else:
                st.subheader("Low Customer Buying Behaviour")
                st.write("This customer falls under the second Group..")
    
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.info("Check if the input columns match the model's expected training features.")
else:
    st.warning("Prediction unavailable because the model file failed to load.")
