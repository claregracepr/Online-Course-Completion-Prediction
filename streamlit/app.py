import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Page config
st.set_page_config(page_title="Online Course Completion Prediction",
                   page_icon="🎓",
                   layout="centered")

st.title("🎓 Online Course Completion Prediction")
st.write("Predict whether a learner will complete an online course")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("online_course_engagement_data.csv")

data = load_data()

# Display dataset
if st.checkbox("Show Dataset"):
    st.dataframe(data)

# Encoding categorical columns
le_course = LabelEncoder()
data["CourseCategory"] = le_course.fit_transform(data["CourseCategory"])

# Features & target
X = data.drop(["CourseCompletion", "UserID"], axis=1)
y = data["CourseCompletion"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model training (Random Forest – same as notebook)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Sidebar inputs
st.sidebar.header("📊 Enter Learner Details")

course_category = st.sidebar.selectbox(
    "Course Category",
    le_course.classes_
)

time_spent = st.sidebar.slider("Time Spent on Course (hours)", 0.0, 100.0, 20.0)
videos_watched = st.sidebar.slider("Number of Videos Watched", 0, 50, 10)
quizzes_taken = st.sidebar.slider("Number of Quizzes Taken", 0, 20, 5)
quiz_score = st.sidebar.slider("Average Quiz Score", 0.0, 100.0, 60.0)
completion_rate = st.sidebar.slider("Completion Rate (%)", 0.0, 100.0, 50.0)
device_type = st.sidebar.selectbox("Device Type", ["Desktop", "Mobile"])

# Encode inputs
course_encoded = le_course.transform([course_category])[0]
device_encoded = 1 if device_type == "Mobile" else 0

input_data = np.array([[course_encoded,
                         time_spent,
                         videos_watched,
                         quizzes_taken,
                         quiz_score,
                         completion_rate,
                         device_encoded]])

# Prediction
if st.button("🔮 Predict Course Completion"):
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    if prediction[0] == 1:
        st.success(f"✅ The learner is likely to COMPLETE the course")
    else:
        st.error(f"❌ The learner is NOT likely to complete the course")

    st.info(f"📈 Completion Probability: **{probability:.2%}**")

# Model accuracy
st.sidebar.markdown("---")
st.sidebar.subheader("📌 Model Performance")
accuracy = model.score(X_test, y_test)
st.sidebar.write(f"Accuracy: **{accuracy:.2%}**")
