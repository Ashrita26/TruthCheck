# 🚀 TruthCheck – AI Text Credibility Analyzer

### Analyze. Verify. Trust.

<p align="center">
  <a href="https://truthcheck-gw7ytvkbvavuppttt5sgu7.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Try%20TruthCheck-6C63FF?style=for-the-badge" alt="Live Demo">
  </a>
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit" alt="Streamlit">
</p>

---

## 🌐 Live Application

**Try the application here:**

👉 https://truthcheck-gw7ytvkbvavuppttt5sgu7.streamlit.app/

## 📌 About the Project

TruthCheck is an AI-based text analysis application developed using **Python and Natural Language Processing (NLP)**.

It analyzes user-provided text to identify sentiment, extract important keywords, and detect selected linguistic patterns such as emotional words, absolute expressions, excessive uppercase usage and repeated exclamation marks.

The application presents these insights through an interactive dashboard.

## 🎯 Objectives

- Analyze the sentiment of written content.
- Extract important keywords using TF-IDF.
- Identify predefined emotional words.
- Detect absolute expressions and exaggerated language patterns.
- Calculate a Language Caution Score.
- Display results through an interactive dashboard.

## ✨ Features

### 1. Sentiment Analysis
Classifies text into three categories:
- 😊 Positive
- 😐 Neutral
- 😞 Negative

### 2. Keyword Extraction
Uses TF-IDF (Term Frequency–Inverse Document Frequency) to identify relevant words and phrases.

### 3. Language Pattern Detection
Detects:
- Emotional words
- Absolute expressions
- Excessive uppercase usage
- Repeated exclamation marks

### 4. Language Caution Score
Generates a score based on selected linguistic patterns to help users identify text that may deserve closer attention.

### 5. Interactive Dashboard
Provides:
- Analysis metrics
- Sentiment visualization
- Extracted keywords
- Language pattern insights
- Downloadable analysis report

## 🛠️ Technologies Used

| Technology | Purpose |
|:---|:---|
| Python | Core programming language |
| Streamlit | Interactive user interface |
| NLTK | Natural Language Processing |
| VADER | Sentiment analysis |
| Scikit-learn | TF-IDF keyword extraction |
| Pandas | Data processing |
| Plotly | Interactive visualizations |

## 🔄 Project Workflow

```text
       User Input
           |
           v
    Text Preprocessing
           |
           v
   +-------+--------+
   |       |        |
   v       v        v
Sentiment  TF-IDF  Language
Analysis   Keywords Pattern Detection
   |       |        |
   +-------+--------+
           |
           v
  Language Caution Score
           |
           v
   Streamlit Dashboard
           |
           v
     Analysis Report
```

## 💻 Installation and Execution

Follow these steps to run TruthCheck locally.

**Step 1: Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/TruthCheck.git
```

**Step 2: Navigate to the project folder**

```bash
cd TruthCheck
```

**Step 3: Create a virtual environment**

```bash
python -m venv venv
```

**Step 4: Activate the virtual environment**

For Windows:

```bash
venv\Scripts\activate
```

**Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 6: Run the application**

```bash
streamlit run app.py
```

The application will open at:

`http://localhost:8501`

## 📁 Project Structure

```text
TruthCheck/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚠️ Limitations

- The application does not independently verify factual claims.
- It does not determine whether information is true or false.
- The caution score is based on predefined linguistic rules.
- Sentiment analysis primarily supports English text.
- Sarcasm and complex contextual meanings may not be detected accurately.

**Important:** A high Language Caution Score does not mean that the text is fake or misleading. It only indicates the presence of selected language patterns.

## 🔮 Future Enhancements

- Multilingual text analysis.
- Transformer-based sentiment analysis.
- Integration with trusted fact-checking sources.
- PDF and DOCX document upload support.
- Improved keyword extraction using larger datasets.
- Highlighting detected language patterns within text.

## 🎓 Project Domain

**Artificial Intelligence | Natural Language Processing | Text Analytics**

---

### Made with Python and Streamlit ❤️

**TruthCheck – Analyze. Verify. Trust.**
