import streamlit as st
import pandas as pd
import joblib

# Load Model
try:
    model = joblib.load("model.pkl")
except Exception as e:
    st.exception(e)
    st.stop()

# Page Config
st.set_page_config(
    page_title="Women Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.stApp{
    background: linear-gradient(
    135deg,
    #f8fafc,
    #e2e8f0,
    #cbd5e1
    );
}

.block-container{
    padding-top:2rem;
}

[data-testid="stMetric"]{
    background:white;
    padding:15px;
    border-radius:12px;
    box-shadow:0px 2px 10px rgba(0,0,0,0.1);
}

.stButton>button{
    width:100%;
    background:#ff1493;
    color:white;
    border-radius:10px;
    height:55px;
    font-size:20px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#c2185b;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# Title Section

st.markdown("""
<h1 style='text-align:center;
color:#0f172a;
font-size:48px;
font-weight:900;'>
🎓 Women Dropout Prediction System
</h1>

<h3 style='text-align:center;
color:#1e293b;
font-weight:bold;'>
Predicting
<span style='color:#ff1493;'>Female Student</span>
Dropout Risk
</h3>
""", unsafe_allow_html=True)

st.markdown("---")

# Dashboard

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.metric("👩 Students", "649")

with c2:
    st.metric("📊 Features", "16")

with c3:
    st.metric("🤖 Algorithm", "RF")

with c4:
    st.metric("🎯 Accuracy", "80.8%")

st.markdown("---")

# Input Form

col1, col2 = st.columns(2)

with col1:

    school = st.selectbox(
        "🏫 School",
        [
            "Carmel","SVCS","Jeevodaya","RVPB","HHS",
            "VVHPS","PragnaGurukula","PVEMS",
            "Presentation","De paul","St Arnalds",
            "st marry's","Govt school","GHP"
        ]
    )

    gender = st.selectbox(
        "👩 Gender",
        ["Female"]
    )

    age = st.selectbox(
        "🎂 Age",
        [15,16,17,18,19,20,21,22]
    )

    address = st.selectbox(
        "📍 Address",
        [
            "Banglore",
            "Mysuru",
            "Mandya",
            "udupi",
            "Manglore",
            "Chamarajanagar",
            "Hassan",
            "Bengaluru",
            "Tumakur",
            "Kolar",
            "Hubbali",
            "Bagalkote",
            "Bidar",
            "Belagavi",
            "Bellari",
            "Kodagu",
            "Dharwad",
            "Chikkaballapura",
            "Dakshina kannada",
            "chikkaMangaluru"
        ]
    )

    family_size = st.selectbox(
        "👨‍👩‍👧 Family Size",
        ["GT3", "LE3"]
    )

    parent_occupation = st.selectbox(
        "💼 Parent Occupation",
        [
            "Farming",
            "Self Employee",
            "Construction worker",
            "contractor",
            " Truck Driver",
            "Agriculture Worker",
            "Carpenter",
            "Provision Business",
            "Hotel Business",
            "Tailor",
            "Fish Harvesting",
            "Water supply tanker",
            "House cleaning"
        ]
    )

    parent_education = st.selectbox(
        "🎓 Parent Education",
        [
            "Less educated",
            "Educated"
        ]
    )

with col2:

    study_time = st.selectbox(
        "📚 Study Time",
        [1,2,3,4]
    )

    school_support = st.selectbox(
        "🏫 School Support",
        ["yes","no"]
    )

    family_support = st.selectbox(
        "🏠 Family Support",
        ["yes","no"]
    )

    attended_nursery = st.selectbox(
        "🧸 Attended Nursery",
        ["yes","no"]
    )

    higher_education = st.selectbox(
        "🎯 Wants Higher Education",
        ["yes","no"]
    )

    grade1 = st.number_input(
        "📑 Grade 1",
        min_value=0,
        max_value=20,
        value=10
    )

    grade2 = st.number_input(
        "📑 Grade 2",
        min_value=0,
        max_value=20,
        value=10
    )

    final_grade = st.number_input(
        "🏆 Final Grade",
        min_value=0,
        max_value=20,
        value=10
    )

    family_income = st.selectbox(
        "💰 Family Income",
        ["Low","Medium","High"]
    )

st.markdown("")

# Prediction Button

if st.button("🔍 Predict Dropout Risk"):

    try:

        input_data = pd.DataFrame({
            "School": [school],
            "Gender": [gender],
            "Age": [age],
            "Address": [address],
            "Family_Size": [family_size],
            "Parent_Occupation": [parent_occupation],
            "Parent_Education": [parent_education],
            "Study_Time": [study_time],
            "School_Support": [school_support],
            "Family_Support": [family_support],
            "Attended_Nursery": [attended_nursery],
            "Wants_Higher_Education": [higher_education],
            "Grade_1": [grade1],
            "Grade_2": [grade2],
            "Final_Grade": [final_grade],
            "Family_Income": [family_income]
        })

        prediction = model.predict(input_data)[0]

        st.markdown("---")

        if prediction == 1:

            st.markdown("""
            <div style='background:#ffdddd;
            padding:20px;
            border-radius:12px;
            text-align:center;
            font-size:24px;
            font-weight:bold;
            color:#8B0000;'>
            ⚠ HIGH RISK: Student may drop out
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div style='background:#ddffdd;
            padding:20px;
            border-radius:12px;
            text-align:center;
            font-size:24px;
            font-weight:bold;
            color:#006400;'>
            ✅ LOW RISK: Student is likely to continue education
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:

        st.exception(e)
