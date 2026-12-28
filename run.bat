@echo off
cd /d %~dp0
call .venv\Scripts\activate
set HF_HUB_OFFLINE=1
streamlit run app.py --browser.gatherUsageStats false --server.address localhost
pause
