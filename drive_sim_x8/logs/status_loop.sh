#!/bin/bash
# every 3 min: status.json from the two pipeline logs (phase/step stay as set by hand in status_base.json)
cd "$(dirname "$0")/.."
while true; do
  python - <<'PY'
import json, time, os
b = json.load(open('logs/status_base.json', encoding='utf-8'))
tail = lambda f: (open(f, encoding='utf-8', errors='replace').read().strip().splitlines() or [''])[-1][:200] if os.path.exists(f) else ''
b['updated'] = time.strftime('%Y-%m-%dT%H:%M:%S'); b['seed0_last'] = tail('logs/s7_seed0.txt'); b['seed1_last'] = tail('logs/s7_seed1.txt')
json.dump(b, open('status.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
PY
  sleep 180
done
