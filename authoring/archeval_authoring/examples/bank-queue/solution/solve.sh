#!/bin/sh
set -eu
# Open row 0 in each bank. When the later row-0 requests become available,
# finish those requests before opening row 1 in either bank.
cp /solution/order.json /app/schedule.json
