@echo off
REM 启动 RAG 前端界面（用 .venv 的 Python，确保依赖正确）
cd /d %~dp0
.venv\Scripts\python.exe -m streamlit run app\Home.py --server.port 8501
