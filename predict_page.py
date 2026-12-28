import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "asd-backend"))
from asd_core import CONSENT_TEXT, MAX_AGE, MIN_AGE, get_supabase, load_model, predict, questions, save_prediction  # noqa: E402

# AQ-10 items. A point is scored for "agree" on items 1, 7, 8, 10 and for
# "disagree" on items 2, 3, 4, 5, 6, 9.
QUESTIONS = [
    ("A1", "I often notice small sounds when others do not", "agree"),
    ("A2", "I usually concentrate more on the whole picture, rather than the small details", "disagree"),
    ("A3", "I find it easy to do more than one thing at once", "disagree"),
    ("A4", "If there is an interruption, I can switch back to what I was doing very quickly", "disagree"),
    ("A5", "I find it easy to ‘read between the lines’ when someone is talking to me", "disagree"),
    ("A6", "I know how to tell if someone listening to me is getting bored", "disagree"),
    ("A7", "When I’m reading a story, I find it difficult to work out the characters’ intentions", "agree"),
    ("A8", "I like to collect information about categories of things", "agree"),
    ("A9", "I find it easy to work out what someone is thinking or feeling just by looking at their face", "disagree"),
    ("A10", "I find it difficult to work out people’s intentions", "agree"),
]


@st.cache_resource
def get_model():
    return load_model()


@st.cache_resource
def get_db():
    return get_supabase()


def show_predict_page():
    st.title("ASD Detection System")
    st.write("Answer each statement, then press Predict.")
    model = get_model()
    asked = [q for q in QUESTIONS if q[0] in questions(model)]

    with st.form("user_data"):
        answers = {}
        for i, (key, text, scored) in enumerate(asked, 1):
            choice = st.radio(f"{i}. {text}", ["Agree", "Disagree"], horizontal=True, key=key)
            answers[key] = int(choice.lower() == scored)
        age = st.number_input("Age (5 to 80)", min_value=MIN_AGE, max_value=MAX_AGE, step=1, value=18)
        sex = st.selectbox("Sex", ["m", "f"], format_func={"m": "Male", "f": "Female"}.get)
        jaundice = st.selectbox("Born with jaundice?", ["no", "yes"])
        family_asd = st.selectbox("Family history of ASD?", ["no", "yes"])
        consent = st.checkbox(CONSENT_TEXT, value=False)
        st.caption("You get your result either way. Without consent, nothing is stored.")
        ok = st.form_submit_button("Predict")

    if ok:
        payload = {**answers, "Age": age, "Sex": sex, "Jaundice": jaundice, "Family_ASD": family_asd}
        label, _ = predict(model, payload)
        db = get_db() if consent else None
        save_error = None
        if db is not None:
            try:
                save_prediction(db, payload, label)
            except Exception as e:
                save_error = e
                print(f"Failed to store prediction in Supabase: {e}")
        elif consent and os.environ.get("SUPABASE_URL"):
            save_error = "Supabase client could not start (check SUPABASE_KEY)"
        if label == 1:
            st.warning("ASD traits detected. Please see a qualified professional for a full assessment.")
        else:
            st.success("No ASD traits detected.")
        st.caption("This is an academic screening aid, not a clinical diagnosis.")
        if save_error is not None:
            st.caption(f"Note: this result was not saved ({save_error}).")
