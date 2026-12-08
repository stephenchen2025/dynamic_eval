#!/bin/bash
python3 -c "import re; print(len(set(w.lower() for w in re.findall(r'[A-Za-z]+', open('/app/doc.txt').read()))))" > /app/answer.txt
