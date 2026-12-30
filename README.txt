TRUTHCHECK - AI TEXT CREDIBILITY ANALYZER
=========================================

Offline-ready Python + Streamlit mini-project.

FOLDER CONTENTS
---------------
app.py             - Complete Streamlit web app (NLTK VADER, Scikit-learn, Pandas, Plotly)
offline_engine.py  - Bonus zero-dependency Python 3 analyzer (no pip install needed)
test_truthcheck.py - Quick test script verifying all 3 sample test cases
requirements.txt   - Python libraries required for app.py
.gitignore         - Keeps virtual environments and cache files out of Git


1. LOCAL SETUP (VS CODE + POWERSHELL ON WINDOWS)
------------------------------------------------
Open the TruthCheck folder in VS Code, open Terminal, and run:

    python -m venv venv
    .\venv\Scripts\Activate.ps1

If PowerShell blocks script execution:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\venv\Scripts\Activate.ps1

Install packages once (requires internet only during installation):

    python -m pip install --upgrade pip
    pip install -r requirements.txt

Download NLTK's VADER dictionary once so the app runs completely offline after:

    python -m nltk.downloader vader_lexicon


2. LOCAL SETUP (macOS / Linux)
------------------------------
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python3 -m nltk.downloader vader_lexicon


3. RUN THE STREAMLIT APP (OFFLINE)
----------------------------------
    streamlit run app.py

Open in your browser:

    http://localhost:8501

To stop the app, press CTRL + C in the terminal.


4. RUN WITH ZERO DEPENDENCIES (OPTIONAL)
----------------------------------------
If you do not want to install any packages yet, run:

    python test_truthcheck.py
    python offline_engine.py


5. PUBLISH ONLINE LATER (FREE VIA STREAMLIT COMMUNITY CLOUD)
------------------------------------------------------------
1. Push this TruthCheck folder (app.py, requirements.txt, .gitignore) to a GitHub repository.
2. Sign in to https://share.streamlit.io with GitHub.
3. Click "Create app", choose your repo, and set Main file path to: app.py
4. Click Deploy. Your app will be live on a public URL.


IMPORTANT LIMITATION
--------------------
TruthCheck does NOT verify whether a statement is factually true or false.
Its Language Caution Score only summarizes detected language signals:
- Emotional words (5 pts each, max 30)
- Absolute expressions (4 pts each, max 20)
- Excessive uppercase letters (>25%: 15 pts)
- Repeated exclamation marks (3 or more: 10 pts)
Higher score = more caution signals detected (0-100).
