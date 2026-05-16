FROM python:3.11-slim

WORKDIR /app

# Add pip configuration
# COPY orchestrator/pip.conf /etc/pip.conf

COPY orchestrator/requirements.txt .
RUN pip install --no-cache-dir --default-timeout=100 --retries=5 -r requirements.txt

COPY shared/ /app/shared/
COPY orchestrator/main.py .


EXPOSE 8000
CMD ["python", "main.py", "--serve", "--port", "8000"]

