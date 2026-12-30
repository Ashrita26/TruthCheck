
import re
import html
import textwrap
from collections import Counter

import nltk
import pandas as pd
import plotly.express as px
import streamlit as st

from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TruthCheck | NLP Text Analyzer",
    page_icon="🔎",
    layout="wide"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f8f9ff;
        color: #172033;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #f0edff,
            #ffffff
        );
        border-right: 1px solid #ddd6fe;
    }

    /* MAIN HEADER */

    .truthcheck-header {
        display: flex;
        align-items: center;
        gap: 22px;
        padding: 25px;
        border-radius: 18px;
        background: linear-gradient(
            115deg,
            #eeeaff,
            #ffffff,
            #e5eaff
        );
        border: 1px solid #dcd8ff;
        margin-bottom: 22px;
        box-shadow: 0 5px 18px rgba(79,70,229,0.08);
    }

    .truthcheck-logo {
        width: 90px;
        height: 90px;
        min-width: 90px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 22px;
        background: linear-gradient(
            145deg,
            #ddd6fe,
            #c7d2fe
        );
        font-size: 55px;
    }

    .truthcheck-header h1 {
        margin: 0;
        font-size: 2.4rem;
        color: #21145f !important;
        letter-spacing: -1px;
    }

    .truthcheck-header h1 span {
        color: #6035d5;
    }

    .truthcheck-header p {
        margin: 5px 0;
        color: #475569 !important;
        font-size: 0.95rem;
    }

    .truthcheck-tagline {
        font-weight: 700;
        color: #5140bd !important;
        font-size: 1.05rem !important;
    }

    /* SIDEBAR BRAND */

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 0 15px 0;
    }

    .sidebar-brand-icon {
        width: 58px;
        height: 58px;
        min-width: 58px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 16px;
        background: linear-gradient(
            145deg,
            #ddd6fe,
            #c7d2fe
        );
        font-size: 34px;
    }

    .sidebar-brand-name {
        color: #3521a8;
        font-size: 1.55rem;
        font-weight: 800;
    }

    .sidebar-brand-tagline {
        color: #64748b;
        font-size: 0.72rem;
    }

    /* TEXT AREA */

    textarea {
        background-color: #ffffff !important;
        color: #172033 !important;
        border-radius: 12px !important;
        border: 1px solid #cbd5e1 !important;
    }

    /* BUTTONS */

    button[kind="primary"] {
        background: linear-gradient(
            90deg,
            #5145cd,
            #304bd4
        ) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    button[kind="primary"] p {
        color: white !important;
    }

    button[kind="secondary"] {
        background: white !important;
        border: 1px solid #c7c2ef !important;
        color: #3521a8 !important;
        border-radius: 10px !important;
    }

    /* METRIC CARDS */

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e0e2f0;
        border-radius: 13px;
        padding: 15px;
        box-shadow: 0 3px 10px rgba(40,40,100,0.04);
    }

    div[data-testid="stMetricValue"] {
        color: #21145f !important;
    }

    /* HIGHLIGHTED TEXT */

    .highlight-box {
        padding: 18px;
        border-radius: 12px;
        background-color: white;
        border: 1px solid #e0e2f0;
        line-height: 1.9;
        font-size: 0.98rem;
        color: #1e293b;
    }

    .sig-emotional {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 3px 5px;
        border-radius: 5px;
        font-weight: 600;
    }

    .sig-absolute {
        background-color: #fef3c7;
        color: #92400e;
        padding: 3px 5px;
        border-radius: 5px;
        font-weight: 600;
    }

    @media (max-width: 650px) {

        .truthcheck-header {
            gap: 12px;
            padding: 15px;
        }

        .truthcheck-logo {
            width: 62px;
            height: 62px;
            min-width: 62px;
            font-size: 35px;
        }

        .truthcheck-header h1 {
            font-size: 1.7rem;
        }
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 3. VADER SENTIMENT SETUP
# =====================================================

@st.cache_resource
def load_vader_analyzer():

    try:
        nltk.data.find("sentiment/vader_lexicon.zip")

    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

    return SentimentIntensityAnalyzer()


try:
    analyzer = load_vader_analyzer()
except Exception:
    analyzer = None


# =====================================================
# 4. WORD LISTS
# =====================================================

EMOTIONAL_WORDS = {
    "shocking", "amazing", "terrifying", "horrible",
    "wonderful", "disaster", "outrageous", "incredible",
    "unbelievable", "devastating", "miracle", "fear",
    "dangerous", "scandal", "brilliant", "evil",
    "stunning", "catastrophic", "revolutionary"
}

ABSOLUTE_WORDS = {
    "always", "never", "everyone", "nobody",
    "impossible", "guaranteed", "undoubtedly",
    "certainly", "all", "none", "completely"
}


SAMPLE_TEXTS = {

    "Positive Example": (
        "The new education system is wonderful and provides amazing "
        "opportunities for students. It helps everyone learn new skills "
        "and build a brighter future."
    ),

    "Negative Example": (
        "This is a shocking disaster. The situation is horrible and "
        "extremely dangerous. Everyone should be worried!"
    ),

    "Neutral Example": (
        "The university conducted its semester examinations on Monday. "
        "Students submitted their answer sheets after completing "
        "the examination."
    )
}


# =====================================================
# 5. TEXT PREPROCESSING
# =====================================================

def preprocess_text(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =====================================================
# 6. SENTIMENT ANALYSIS
# =====================================================

def analyze_sentiment(text):

    scores = analyzer.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"

    elif compound <= -0.05:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return sentiment, scores


# =====================================================
# 7. TF-IDF KEYWORD EXTRACTION
# =====================================================

def extract_keywords(text):

    cleaned = preprocess_text(text)

    if len(cleaned.split()) < 2:
        return []

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=15
        )

        matrix = vectorizer.fit_transform([cleaned])

        terms = vectorizer.get_feature_names_out()

        scores = matrix.toarray()[0]

        ranked = sorted(
            zip(terms, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            {
                "Keyword": word,
                "TF-IDF Score": round(float(score), 3)
            }
            for word, score in ranked[:10]
        ]

    except ValueError:
        return []


# =====================================================
# 8. LANGUAGE SIGNAL DETECTION
# =====================================================

def find_language_signals(text):

    words = re.findall(r"[a-zA-Z]+", text.lower())

    word_counts = Counter(words)

    emotional = sorted(
        set(words) & EMOTIONAL_WORDS
    )

    absolute = sorted(
        set(words) & ABSOLUTE_WORDS
    )

    letters = [
        char for char in text
        if char.isalpha()
    ]

    uppercase_count = sum(
        1 for char in letters
        if char.isupper()
    )

    uppercase_ratio = (
        uppercase_count / len(letters)
        if letters else 0
    )

    return {

        "emotional": emotional,

        "absolute": absolute,

        "emotional_occurrences": sum(
            word_counts[w] for w in emotional
        ),

        "absolute_occurrences": sum(
            word_counts[w] for w in absolute
        ),

        "uppercase_ratio": uppercase_ratio,

        "exclamations": text.count("!"),

        "questions": text.count("?")
    }


# =====================================================
# 9. LANGUAGE CAUTION SCORE
# =====================================================

def calculate_caution_score(signals):

    emotional_points = min(
        signals["emotional_occurrences"] * 5,
        30
    )

    absolute_points = min(
        signals["absolute_occurrences"] * 4,
        20
    )

    uppercase_points = (
        15 if signals["uppercase_ratio"] > 0.25 else 0
    )

    punctuation_points = (
        10 if signals["exclamations"] >= 3 else 0
    )

    total = min(
        100,
        emotional_points
        + absolute_points
        + uppercase_points
        + punctuation_points
    )

    if total >= 35:
        level = "Elevated"

    elif total >= 15:
        level = "Moderate"

    else:
        level = "Low"

    breakdown = {
        "Emotional words": emotional_points,
        "Absolute expressions": absolute_points,
        "Excessive uppercase": uppercase_points,
        "Repeated exclamations": punctuation_points
    }

    return total, level, breakdown


# =====================================================
# 10. HIGHLIGHT LANGUAGE PATTERNS
# =====================================================

def highlight_text_html(text):

    parts = re.split(r"([a-zA-Z]+)", text)

    rendered = []

    for part in parts:

        lower = part.lower()

        safe_part = html.escape(part)

        if lower in EMOTIONAL_WORDS:

            rendered.append(
                f'<span class="sig-emotional">{safe_part}</span>'
            )

        elif lower in ABSOLUTE_WORDS:

            rendered.append(
                f'<span class="sig-absolute">{safe_part}</span>'
            )

        else:

            rendered.append(safe_part)

    return "".join(rendered).replace("\n", "<br>")


# =====================================================
# 11. DOWNLOAD REPORT
# =====================================================

def build_report(
    user_text,
    sentiment,
    sentiment_scores,
    signals,
    caution_score,
    caution_level,
    keywords
):

    keyword_lines = (
        "\n".join(
            f"- {item['Keyword']} "
            f"({item['TF-IDF Score']:.3f})"
            for item in keywords
        )
        if keywords
        else "Not enough meaningful words."
    )

    emotional_text = (
        ", ".join(signals["emotional"])
        if signals["emotional"]
        else "None detected"
    )

    absolute_text = (
        ", ".join(signals["absolute"])
        if signals["absolute"]
        else "None detected"
    )

    return f"""
TRUTHCHECK - TEXT ANALYSIS REPORT
=================================

Word Count: {len(user_text.split())}

Sentiment: {sentiment}

Language Caution Score:
{caution_score}/100 ({caution_level})


SENTIMENT BREAKDOWN
-------------------

Positive: {sentiment_scores['pos']:.3f}
Neutral: {sentiment_scores['neu']:.3f}
Negative: {sentiment_scores['neg']:.3f}
Compound: {sentiment_scores['compound']:.3f}


LANGUAGE PATTERNS
-----------------

Emotional Words: {emotional_text}

Absolute Expressions: {absolute_text}

Uppercase Ratio:
{signals['uppercase_ratio'] * 100:.1f}%

Exclamation Marks: {signals['exclamations']}

Question Marks: {signals['questions']}


KEYWORDS
--------

{keyword_lines}


ORIGINAL TEXT
-------------

{user_text}


NOTE:
This tool identifies language patterns and sentiment.
It does not verify whether the text is factually true or false.
"""


# =====================================================
# 12. MAIN HEADER
# =====================================================

# =====================================================
# 12. MAIN HEADER
# =====================================================

st.html("""
<div class="truthcheck-header">

    <div class="truthcheck-logo">
        🛡️
    </div>

    <div>
        <h1>Truth<span>Check</span></h1>

        <p class="truthcheck-tagline">
            Analyze. Verify. Trust.
        </p>

        <p>
            <strong>AI Text Credibility Analyzer</strong>
            — Understand the language behind the text.
        </p>

        <p>
            Analyze sentiment, TF-IDF keywords, and selected
            linguistic patterns using Python and NLP.
        </p>
    </div>

</div>
""")
# =====================================================
# 13. SIDEBAR
# =====================================================
st.html("""
<div class="sidebar-brand">

    <div class="sidebar-brand-icon">
        🛡️
    </div>

    <div>
        <div class="sidebar-brand-name">
            TruthCheck
        </div>

        <div class="sidebar-brand-tagline">
            Analyze. Verify. Trust.
        </div>
    </div>

</div>
""")

# =====================================================
# 14. TEXT INPUT
# =====================================================

st.subheader("Enter text for analysis")

user_text = st.text_area(
    "Paste your paragraph or statement below:",
    key="input_text",
    height=190,
    placeholder=(
        "Enter a news article, social media post, "
        "or any paragraph you want to analyze..."
    )
)

analyze_button = st.button(
    "🔎 Analyze Text",
    type="primary",
    use_container_width=True
)


# =====================================================
# 15. ANALYSIS RESULTS
# =====================================================

if analyze_button:

    if not user_text.strip():

        st.warning(
            "Please enter some text before analyzing."
        )

    elif len(user_text.split()) < 5:

        st.warning(
            "Please enter at least five words for meaningful analysis."
        )

    elif analyzer is None:

        st.error(
            "VADER is unavailable. Run: "
            "python -m nltk.downloader vader_lexicon"
        )

    else:

        with st.spinner("Analyzing your text..."):

            sentiment, sentiment_scores = analyze_sentiment(
                user_text
            )

            keywords = extract_keywords(user_text)

            signals = find_language_signals(user_text)

            caution_score, caution_level, breakdown = (
                calculate_caution_score(signals)
            )

        st.markdown("---")

        st.header("📊 Analysis Results")

        # METRIC CARDS

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Language Caution Score",
            f"{caution_score}/100"
        )

        col2.metric(
            "Caution Level",
            caution_level
        )

        col3.metric(
            "Sentiment",
            sentiment
        )

        col4.metric(
            "Word Count",
            len(user_text.split())
        )

        st.caption(
            "Higher caution scores indicate more selected language "
            "signals. They do not indicate that the text is false."
        )

        # SENTIMENT CHART

        st.subheader("📈 Sentiment Analysis")

        sentiment_df = pd.DataFrame({
            "Sentiment": [
                "Positive",
                "Neutral",
                "Negative"
            ],

            "Score": [
                sentiment_scores["pos"],
                sentiment_scores["neu"],
                sentiment_scores["neg"]
            ]
        })

        fig = px.bar(
            sentiment_df,
            x="Sentiment",
            y="Score",
            color="Sentiment",

            color_discrete_map={
                "Positive": "#16a34a",
                "Neutral": "#64748b",
                "Negative": "#dc2626"
            },

            title="Sentiment Distribution (VADER)",

            range_y=[0, 1]
        )

        fig.update_layout(
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font_color="#172033",
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # HIGHLIGHTED TEXT

        st.subheader("Highlighted Language Patterns")

        highlighted = highlight_text_html(user_text)

        highlighted_html = (
            '<div class="highlight-box">'
            + highlighted
            + '</div>'
        )

        st.markdown(
            highlighted_html,
            unsafe_allow_html=True
        )

        st.caption(
            "Red: Emotional words | Amber: Absolute expressions"
        )

        # LANGUAGE SIGNALS

        st.subheader("Language Pattern Analysis")

        c1, c2 = st.columns(2)

        with c1:

            st.markdown("**Emotional words detected**")

            if signals["emotional"]:

                st.write(
                    ", ".join(signals["emotional"])
                )

            else:

                st.success("No selected emotional words detected.")

            st.markdown("**Absolute expressions detected**")

            if signals["absolute"]:

                st.write(
                    ", ".join(signals["absolute"])
                )

            else:

                st.success("No selected absolute expressions detected.")

            st.markdown("**Caution score breakdown**")

            breakdown_df = pd.DataFrame([
                {
                    "Signal Rule": name,
                    "Points Added": points
                }
                for name, points in breakdown.items()
            ])

            st.dataframe(
                breakdown_df,
                use_container_width=True,
                hide_index=True
            )

        with c2:

            st.metric(
                "Uppercase character ratio",
                f"{signals['uppercase_ratio'] * 100:.1f}%"
            )

            st.metric(
                "Exclamation marks",
                signals["exclamations"]
            )

            st.metric(
                "Question marks",
                signals["questions"]
            )

            st.metric(
                "VADER compound score",
                f"{sentiment_scores['compound']:.3f}"
            )

        # KEYWORD EXTRACTION

        st.subheader("Important Keywords (TF-IDF)")

        if keywords:

            keyword_df = pd.DataFrame(keywords)

            st.dataframe(
                keyword_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Not enough meaningful words for keyword extraction."
            )

        # ANALYSIS SUMMARY

        st.subheader("Analysis Summary")

        st.write(
            f"Detected sentiment: **{sentiment}** "
            f"(compound: {sentiment_scores['compound']:.3f})"
        )

        st.write(
            f"Detected **{len(signals['emotional'])}** unique "
            f"emotional words and **{len(signals['absolute'])}** "
            f"unique absolute expressions."
        )

        st.write(
            f"Language Caution Score: **{caution_score}/100 "
            f"({caution_level})**."
        )

        st.info(
            "Language patterns alone cannot establish whether "
            "a statement is true, false, or misleading."
        )

        # DOWNLOAD REPORT

        report_text = build_report(
            user_text=user_text,
            sentiment=sentiment,
            sentiment_scores=sentiment_scores,
            signals=signals,
            caution_score=caution_score,
            caution_level=caution_level,
            keywords=keywords
        )

        st.download_button(
            label="📥 Download Analysis Report",
            data=report_text,
            file_name="truthcheck_report.txt",
            mime="text/plain",
            use_container_width=True
        )

        st.success(
            "Text analysis completed successfully!"
        )
