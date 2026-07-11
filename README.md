# AI Academic Assistant (RAG System)

---

## Prerequisites

Ensure you have Python 3.8 or higher installed on your local machine.

### Required Python Packages

    pip install streamlit google-generativeai scikit-learn numpy

### Access Credentials

You will need a valid Google Gemini API Key. You can generate one for free by visiting:
https://aistudio.google.com/app/apikey

---

## Project Structure

    ├── app.py              # Main Full-Stack Application Script (UI, Retrieval, LLM Pipeline)
    └── README.md           # Project Documentation
---

## Steps to Run the Script Locally

Follow these precise steps in your local environment terminal:

### Step 1: Clone the Repository
Navigate to your working directory and pull down the project files.

### Step 2: Set Up Your Project File
Ensure the main file containing the application code is named exactly app.py.

### Step 3: Run the Streamlit Server

    python -m streamlit run app.py

### Step 4: Access the Interface
Once the server launches, open your web browser and navigate to the local network port address outputted by your terminal.

### Step 5: Initialize the Tutor
1. Paste your Gemini API Key into the masked text field inside the left sidebar.
2. Review the default loaded course materials listed below it.
3. Submit a question in the main chat field (e.g., "How do word embeddings represent semantic text similarity?") to receive an explanation!

---
