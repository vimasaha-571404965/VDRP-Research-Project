FROM python:3.12-slim
# Packages are installed at build time: the container has no internet when it runs
RUN pip install --no-cache-dir numpy==2.1.3 pandas==2.2.3 scikit-learn==1.5.2
RUN useradd --uid 1000 --create-home runner
COPY harness.py /app/harness.py
USER runner
ENTRYPOINT ["python", "/app/harness.py"]
