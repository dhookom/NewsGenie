FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir -U pip

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src

ENV PYTHONPATH=/app/src
ENV STREAMLIT_SERVER_PORT=8555

EXPOSE 8555

# Production UI: real NewsAPI/Tavily retrieval, verification, trust scores (see news_genie).
# For the linear scaffold only, run: streamlit run src/main.py
ENTRYPOINT ["/bin/sh", "-c", "exec streamlit run src/news_genie/streamlit_app.py --server.address=0.0.0.0 --server.port=${STREAMLIT_SERVER_PORT:-8555}"]
