#!/bin/bash
python3 -c "print(sum(int(x) for x in open('/app/numbers.txt').read().split()))" > /app/answer.txt
