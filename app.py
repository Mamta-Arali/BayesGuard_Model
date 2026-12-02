import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------
st.set_page_config(page_title="BayesGuard", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "bayesguard_model.joblib"

NAVY = "#1F3A5F"
RED = "#B42318"
GREEN = "#067647"
GREY = "#667085"

st.markdown(
    f"""
    <style>
    .block-container {{ max-width: 820px; padding-top: 2.2rem; }}
    #MainMenu, footer {{ visibility: hidden; }}
    .bg-header {{
        border-bottom: 2px solid {NAVY};
        padding-bottom: 0.9rem; margin-bottom: 1.4rem;
    }}
    .bg-title {{ font-size: 2.1rem; font-weight: 700; color: {NAVY}; margin: 0; letter-spacing: -0.5px; }}
    .bg-sub {{ color: {GREY}; font-size: 1rem; margin-top: 0.2rem; }}
    .bg-card {{
        background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 10px;
        padding: 1.1rem 1.3rem; margin-bottom: 1rem;
    }}
    .bg-label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: {GREY}; font-weight: 600; }}
    .bg-value {{ font-size: 2rem; font-weight: 700; margin-top: 0.15rem; }}
    .bg-verdict {{ border-radius: 10px; padding: 1rem 1.3rem; margin: 0.4rem 0 1rem 0; border-left: 6px solid; }}
    .bg-verdict-title {{ font-size: 1.25rem; font-weight: 700; margin: 0; }}
    .bg-verdict-text {{ font-size: 0.92rem; margin: 0.2rem 0 0 0; color: #344054; }}
    .bg-note {{ font-size: 0.85rem; color: {GREY}; }}
    div.stButton > button {{ border-radius: 8px; font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# MODEL
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()
vectorizer = model.named_steps["vectorizer"]
classifier = model.named_steps["classifier"]
CLASSES = list(classifier.classes_)


def analyze(text: str):
    probs = model.predict_proba([text])[0]
    p = dict(zip(CLASSES, probs))
    return float(p.get("spam", 0.0)), float(p.get("ham", 0.0))


def top_words(text: str, n: int = 6):
    """Words in the email that pushed the model toward spam or legitimate."""
    X = vectorizer.transform([text])
    idx = X.nonzero()[1]
    if len(idx) == 0:
        return pd.DataFrame(), pd.DataFrame()
    vocab = np.array(vectorizer.get_feature_names_out())
    spam_i, ham_i = CLASSES.index("spam"), CLASSES.index("ham")
    log_ratio = classifier.feature_log_prob_[spam_i] - classifier.feature_log_prob_[ham_i]
    counts = np.asarray(X[0, idx].todense()).ravel()
    score = log_ratio[idx] * counts
    df = pd.DataFrame({"Word": vocab[idx], "Influence": score})
    spam_df = df[df["Influence"] > 0].sort_values("Influence", ascending=False).head(n)
    ham_df = df[df["Influence"] < 0].sort_values("Influence").head(n)
    return spam_df, ham_df


# ------------------------------------------------------------------
# EXAMPLES
# ------------------------------------------------------------------
EXAMPLE_SPAM = (
    "Congratulations! You have won a free prize. "
    "Claim your reward now by clicking the link below!"
)
EXAMPLE_HAM = (
    "Hello, please attend our project meeting tomorrow at 10 AM. Thank you."
)


def load_spam():
    st.session_state.email_input = EXAMPLE_SPAM


def load_ham():
    st.session_state.email_input = EXAMPLE_HAM


def clear_text():
    st.session_state.email_input = ""


# ------------------------------------------------------------------
# HEADER
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="bg-header">
        <p class="bg-title">BayesGuard</p>
        <p class="bg-sub">Email spam classification using Bayes' Theorem and a Multinomial Naive Bayes model</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="bg-note">Educational prototype. Predictions are statistical estimates '
    "and are not a guarantee of email safety.</p>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# INPUT
# ------------------------------------------------------------------
st.markdown('<p class="bg-label">Sample emails</p>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.button("Load spam example", on_click=load_spam, width="stretch")
c2.button("Load legitimate example", on_click=load_ham, width="stretch")
c3.button("Clear", on_click=clear_text, width="stretch")

email_text = st.text_area(
    "Email content",
    height=200,
    key="email_input",
    placeholder="Paste or type the email text here...",
)

analyze_clicked = st.button("Analyze email", type="primary", width="stretch")

# ------------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------------
if analyze_clicked:
    if not email_text.strip():
        st.warning("Please enter an email before analyzing.")
    else:
        spam_p, ham_p = analyze(email_text)
        is_spam = spam_p >= ham_p
        confidence = max(spam_p, ham_p)

        if is_spam:
            color, bg = RED, "#FEF3F2"
            title = "Classified as Spam"
        else:
            color, bg = GREEN, "#ECFDF3"
            title = "Classified as Legitimate"

        if confidence < 0.65:
            note = "Low confidence. The model is close to undecided on this message."
        elif confidence < 0.90:
            note = "Moderate confidence."
        else:
            note = "High confidence."

        st.markdown(
            f"""
            <div class="bg-verdict" style="background:{bg}; border-color:{color};">
                <p class="bg-verdict-title" style="color:{color};">{title}</p>
                <p class="bg-verdict-text">Model confidence: {confidence*100:.1f}%. {note}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2)
        m1.markdown(
            f'<div class="bg-card"><div class="bg-label">Spam probability</div>'
            f'<div class="bg-value" style="color:{RED};">{spam_p*100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
        m2.markdown(
            f'<div class="bg-card"><div class="bg-label">Legitimate probability</div>'
            f'<div class="bg-value" style="color:{GREEN};">{ham_p*100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )

        # Probability chart
        st.markdown('<p class="bg-label">Probability distribution</p>', unsafe_allow_html=True)
        prob_df = pd.DataFrame(
            {"Category": ["Legitimate", "Spam"], "Probability": [ham_p, spam_p]}
        )
        base = alt.Chart(prob_df).encode(
            y=alt.Y("Category:N", sort=["Spam", "Legitimate"], title=None,
                    axis=alt.Axis(labelFontSize=13, labelColor="#344054")),
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", title=None, grid=True, tickCount=5)),
        )
        bars = base.mark_bar(size=34, cornerRadiusEnd=4).encode(
            color=alt.Color("Category:N",
                            scale=alt.Scale(domain=["Spam", "Legitimate"], range=[RED, GREEN]),
                            legend=None)
        )
        labels = base.mark_text(align="left", dx=6, fontSize=13, fontWeight="bold",
                                color="#1B2430").encode(
            text=alt.Text("Probability:Q", format=".1%")
        )
        st.altair_chart(
            (bars + labels).properties(height=150).configure_view(strokeWidth=0),
            width="stretch",
        )

        # Word-level explanation
        spam_df, ham_df = top_words(email_text)
        if len(spam_df) or len(ham_df):
            st.markdown('<p class="bg-label">Key words influencing the result</p>',
                        unsafe_allow_html=True)
            w1, w2 = st.columns(2)
            with w1:
                st.caption("Pushing toward spam")
                if len(spam_df):
                    st.dataframe(spam_df.assign(Influence=spam_df["Influence"].round(2)),
                                 hide_index=True, width="stretch")
                else:
                    st.caption("None found")
            with w2:
                st.caption("Pushing toward legitimate")
                if len(ham_df):
                    st.dataframe(ham_df.assign(Influence=(-ham_df["Influence"]).round(2)),
                                 hide_index=True, width="stretch")
                else:
                    st.caption("None found")
            st.markdown(
                '<p class="bg-note">Influence is the log-likelihood ratio of a word under the '
                "spam and legitimate classes, multiplied by how often it appears.</p>",
                unsafe_allow_html=True,
            )

# ------------------------------------------------------------------
# ABOUT
# ------------------------------------------------------------------
st.write("")
with st.expander("About BayesGuard"):
    st.write(
        "BayesGuard applies Bayes' theorem, P(Spam | words) is proportional to "
        "P(words | Spam) x P(Spam), using a Multinomial Naive Bayes classifier "
        "with word-count features."
    )
    st.write(
        "The model is trained on the Apache SpamAssassin Public Corpus plus a small "
        "set of modern example messages, for educational demonstration."
    )
    st.write(
        "Limitations: the model does not inspect attachments, verify the sender, "
        "or validate links. Short messages carry little evidence, so results for "
        "very short text are less reliable."
    )

st.divider()
st.caption("BayesGuard | Probability and Random Variables | Educational Machine Learning Project")
