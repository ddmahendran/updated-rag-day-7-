# DocDesk – RAG-Based AI Chatbot

## Project Overview
DocDesk is a Retrieval-Augmented Generation (RAG) chatbot developed as part of my Day 7 Generative AI Internship task. It allows users to interact with uploaded documents and webpage content, retrieve relevant information, and generate AI-powered answers with source citations.

## Features
- Upload PDF, DOCX, TXT, and Markdown documents.
- Add webpage URLs and extract their content.
- Generate embeddings for semantic search.
- Retrieve relevant information from documents.
- Google Search grounding for external information.
- Source citations in generated answers.
- Conversation history with a context window.
- Streamlit-based user interface.

## Technologies Used
- Python
- Streamlit
- Google Gemini API
- Gemini Embeddings
- Retrieval-Augmented Generation (RAG)
- Vector Similarity Search

## Installation

1. Clone the repository:

   `git clone https://github.com/ddmahendran/updated-rag-day-7-.git`

2. Navigate to the project folder:

   `cd updated-rag-day-7-`

3. Create a virtual environment:

   `python -m venv venv`

4. Activate it on Windows:

   `venv\Scripts\activate`

5. Install dependencies:

   `pip install -r requirements.txt`

6. Set your Gemini API key as an environment variable:

   PowerShell:
   `$env:GEMINI_API_KEY="YOUR_API_KEY"`

7. Run the application:

   `streamlit run appp_safe.py`

## Security
Never upload API keys, passwords, `.env` files, or private credentials to GitHub.

## Internship
**Day:** 7  
**Project:** DocDesk – RAG-Based AI Chatbot  
**Purpose:** Hands-on learning and implementation of Generative AI and RAG concepts.
