FROM mcr.microsoft.com/playwright/python:v1.48.0-jammy

WORKDIR /sandbox
RUN pip install --no-cache-dir playwright==1.48.0
COPY sandbox_inspect.py /sandbox/sandbox_inspect.py

USER pwuser
ENTRYPOINT ["python3", "/sandbox/sandbox_inspect.py"]
