# CampusMind AI
Offline question answering over a university PDF, with page citations. Developer: Pilumari Charan Kumar.

## Setup (Windows, needs internet once)
1. Install Python 3.11, Git and Ollama.
2. Double-click `setup.bat` (downloads packages and both models).
3. Double-click `run.bat`, then upload the PDF.

Suggested document: AICTE Model Curriculum, CSE (AI&DS): https://aicte.gov.in/sites/default/files/CS%20(AIDS).pdf

## How it works
PDF -> PyMuPDF (per page) -> chunks -> MiniLM embeddings -> FAISS top 3 -> Qwen2.5 1.5B -> citation check

## Evaluation
Fill `data/questions.csv`, open Model Evaluation, run, review each row, download Excel.
Baseline is 500/100 characters, improved is 1000/100; all else is fixed.
- Accuracy: reviewed correct answers / 25 (preliminary: 60% word overlap).
- Hallucination rate: answers with unsupported content / 25 (mark by hand).
- Citation correctness: answerable questions citing the expected page / 20.
- Rejection rate: absent questions refused / 5.

## Privacy and limits
The model and embeddings run locally. Test with Wi-Fi off. Scanned PDFs and complex tables are weak spots.
A valid page number does not prove the answer is right.

## AI tools used
Claude (code and documentation). Add any others.

## GitHub
    git init
    git add .
    git commit -m "CampusMind AI"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/CampusMind-AI.git
    git push -u origin main
