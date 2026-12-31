#!/usr/bin/env bash
# Fetch FinanceBench (questions, evidence labels and the 84 filings they refer to). Data is not redistributed here.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://raw.githubusercontent.com/patronus-ai/financebench/main
mkdir -p data/raw/pdfs
curl -sfL -o data/raw/questions.jsonl "$BASE/data/financebench_open_source.jsonl"
python3 -c 'import json
for d in sorted({json.loads(l)["doc_name"] for l in open("data/raw/questions.jsonl")}): print(d)' |
while read -r doc; do
  [ -s "data/raw/pdfs/$doc.pdf" ] || curl -sfL -o "data/raw/pdfs/$doc.pdf" "$BASE/pdfs/$doc.pdf"
done
echo "$(ls data/raw/pdfs | wc -l) filings in data/raw/pdfs"
