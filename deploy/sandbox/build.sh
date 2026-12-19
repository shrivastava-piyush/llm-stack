#!/usr/bin/env bash
# Build the job sandbox image (llm-sandbox). No sudo: needs membership in the docker group.
set -euo pipefail
cd "$(dirname "$0")"
docker build -t llm-sandbox:3 .
docker run --rm --network none llm-sandbox:3 python -c "import numpy, pandas, pypdf, docx, openpyxl, duckdb, polars, pyarrow; print('sandbox ok', numpy.__version__, pandas.__version__, duckdb.__version__, polars.__version__, pyarrow.__version__)"
