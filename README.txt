# 🚀 TruthCheck – AI Text Credibility Analyzer

### An NLP-Based Application for Analyzing Textual Patterns and Language Caution

## 🌐 Live Demo

**Try the application here:**

👉 https://truthcheck-gw7ytvkbvavuppttt5sgu7.streamlit.app/

## 📌 About the Project

TruthCheck is a Natural Language Processing (NLP)-based application designed to analyze textual content and identify language patterns that may require closer attention.

The application examines text using sentiment analysis, keyword extraction, emotional word detection, and linguistic pattern analysis.

It generates a Language Caution Score based on selected textual indicators and presents the results through an interactive dashboard.

The main objective is to demonstrate how NLP techniques can help users understand the tone and language characteristics of digital content.

## 🎯 Project Objectives

- Analyze the sentiment and emotional tone of text.
- Extract important keywords from user input.
- Identify emotionally charged expressions.
- Detect absolute and exaggerated language patterns.
- Calculate a Language Caution Score.
- Present the analysis through an interactive dashboard.

## ✨ Key Features

### 1. Sentiment Analysis
Analyzes the emotional tone of the input text and classifies it as positive, negative, or neutral using VADER.

### 2. Keyword Extraction
Uses TF-IDF to identify important words and display relevant keywords from the given text.

### 3. Emotional Language Detection
Identifies predefined emotional expressions that may indicate strongly opinionated language.

### 4. Absolute Expression Detection
Detects expressions such as "always", "never", "everyone", and "completely".

### 5. Language Caution Score
Generates a score based on selected linguistic indicators, including emotional words, absolute expressions, uppercase usage, and excessive punctuation.

### 6. Interactive Dashboard
Displays analysis results using charts, metrics, and visual representations.

### 7. Downloadable Analysis Report
Allows users to download a report containing the analysis results.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| NLTK | Sentiment analysis |
| VADER | Sentiment classification |
| Scikit-learn | TF-IDF keyword extraction |
| Pandas | Data processing |
| Plotly | Interactive visualizations |

## ⚙️ How It Works

1. User enters text into the application.
2. The text is processed using NLP techniques.
3. VADER performs sentiment analysis.
4. TF-IDF extracts important keywords.
5. Linguistic patterns and emotional expressions are detected.
6. A Language Caution Score is calculated.
7. Results are displayed on the Streamlit dashboard.

## 📂 Project Structure

```text
TruthCheck/
│
├── app.py
├── offline_engine.py
├── test_truthcheck.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Setup

### Prerequisites

- Python 3.x
- Git
- Visual Studio Code

### Step 1: Clone the Repository

```bash
git clone https://github.com/Ashrita26/TruthCheck.git
cd TruthCheck
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Project Domain

**Artificial Intelligence | Natural Language Processing | Text Analytics**

## ⚠️ Limitations

- The application does not verify factual claims or determine whether information is true or false.
- The Language Caution Score is based on predefined linguistic indicators.
- VADER is primarily designed for English-language sentiment analysis.
- Sarcasm, context, and complex linguistic expressions may not always be interpreted correctly.
- Keyword extraction is a basic TF-IDF demonstration.

## 🔮 Future Enhancements

- Integration of advanced transformer-based NLP models.
- Improved contextual sentiment analysis.
- Support for multiple languages.
- Integration with reliable fact-checking sources.
- Improved keyword extraction using larger text datasets.

## 👩‍💻 Project Information

**Project Name:** TruthCheck – AI Text Credibility Analyzer

📊 Project Domain

Artificial Intelligence | Natural Language Processing | Text Analytics

⚠️ Limitations

The application does not verify factual claims or determine whether information is true or false.

The Language Caution Score is based on predefined linguistic indicators.

VADER is primarily designed for English-language sentiment analysis.

Sarcasm, context, and complex linguistic expressions may not always be interpreted correctly.

Keyword extraction is a basic TF-IDF demonstration.

🔮 Future Enhancements

Integration of advanced transformer-based NLP models.

Improved contextual sentiment analysis.

Support for multiple languages.

Integration with reliable fact-checking sources.

Improved keyword extraction using larger text datasets.

👩‍💻 Project Information

Project Name: TruthCheck – AI Text Credibility Analyzer

Domain: Natural Language Processing

Framework: Streamlit

Programming Language: Python

💡 Conclusion

TruthCheck demonstrates how Natural Language Processing can be used to analyze textual patterns and understand the language characteristics of digital content.

Analyze the language. Understand the patterns. Think before you trust.
