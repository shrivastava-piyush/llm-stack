# Job sandbox for the `python` tool: no network at run time (docker run --network none), no home, read-only root.
FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN pip install --no-cache-dir numpy==2.3.5 pandas==2.3.3 pypdf==7.4.0 python-docx==1.2.0 openpyxl==3.1.5 \
    duckdb==2.0.1 polars==2.2.0 pyarrow==26.0.1 \
 && useradd --create-home --uid 1000 sandbox
COPY sitecustomize.py /usr/local/lib/python3.12/site-packages/sitecustomize.py
ENV PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp HOME=/tmp
WORKDIR /work
