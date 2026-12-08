#!/bin/bash
mkdir -p /logs/verifier
expected=$(python3 -c "import re; print(len(set(w.lower() for w in re.findall(r'[A-Za-z]+', open('/app/doc.txt').read()))))")
got=$(cat /app/answer.txt 2>/dev/null | tr -d '[:space:]')
if [ "$got" = "$expected" ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
