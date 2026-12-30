# TruthCheck – AI Text Credibility Analyzer

### Analyze. Verify. Trust.

🔗 **Live Application:** https://truthcheck-gw7ytvkbvavuppttt5sgu7.streamlit.app/

## 📌 About the Project

TruthCheck is a Python-based Natural Language Processing (NLP) application designed to analyze written content and identify sentiment, important keywords, and selected linguistic patterns.

The application helps users understand the language and emotional tone behind a paragraph, news article, product review, or social media post through an interactive dashboard.

## 🎯 Project Objectives

- Analyze the sentiment of user-provided text.
- Identify important keywords using TF-IDF.
- Detect predefined emotional and absolute expressions.
- Identify uppercase usage and repeated exclamation marks.
- Generate a Language Caution Score based on selected linguistic patterns.
- Present the results through an interactive dashboard.

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web interface |
| NLTK | Natural Language Processing |
| VADER | Sentiment analysis |
| Scikit-learn | TF-IDF keyword extraction |
| Pandas | Data processing |
| Plotly | Data visualization |

## 🚀 Key Features

**1. Sentiment Analysis**

Classifies text into:
- Positive
- Negative
- Neutral

**2. Keyword Extraction**

Uses TF-IDF to identify relevant words and phrases from the submitted text.

**3. Language Pattern Detection**

Identifies:
- Emotional words
- Absolute expressions
- Excessive uppercase usage
- Repeated exclamation marks

**4. Language Caution Score**

Generates a score based on the detected language patterns to help users identify text that may deserve closer attention.

**5. Interactive Dashboard**

Displays analysis results, sentiment visualization, extracted keywords, and a downloadable report.

## 🏗️ Project Workflow

1. User enters text into the application.
2. Text is preprocessed.
3. VADER performs sentiment analysis.
4. TF-IDF extracts keywords.
5. Language patterns are identified.
6. A Language Caution Score is calculated.
7. Results are displayed on the Streamlit dashboard.

## 💻 Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/TruthCheck.git
```

Navigate to the project directory:

```bash
cd TruthCheck
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 📂 Project Structure

```text
TruthCheck/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚠️ Limitations

- TruthCheck does not independently verify factual claims.
- It does not determine whether news or information is true or false.
- The caution score is based on predefined linguistic rules.
- Sentiment analysis primarily supports English text.
- Sarcasm and complex contextual meanings may not be identified accurately.

**Note:** A high Language Caution Score does not mean that the text is fake or misleading. It only indicates the presence of selected language patterns.

## 🔮 Future Enhancements

- Multilingual text analysis.
- Transformer-based sentiment analysis.
- Integration with trusted fact-checking sources.
- PDF and document upload support.
- Improved keyword extraction using larger text collections.

## 👩‍💻 Project Domain

Artificial Intelligence | Natural Language Processing | Text Analytics

---

**TruthCheck – Analyze. Verify. Trust.**
