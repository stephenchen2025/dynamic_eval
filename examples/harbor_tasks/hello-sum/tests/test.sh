#!/bin/bash
mkdir -p /logs/verifier
expected=$(python3 -c "import re; print(sum(int(x) for x in re.split(r'[,\s]+', open('/app/numbers.txt').read()) if x))")
got=$(cat /app/answer.txt 2>/dev/null | tr -d '[:space:]')
if [ "$got" = "$expected" ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
