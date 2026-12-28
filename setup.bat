@echo off
cd /d %~dp0
py -3.11 -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:1.5b
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
pause
