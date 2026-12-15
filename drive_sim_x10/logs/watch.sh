#!/bin/bash
# wait until file contains pattern
until grep -q "$2" "$1" 2>/dev/null; do sleep 10; done; tail -n 3 "$1"
