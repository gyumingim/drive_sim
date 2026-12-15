# usage: bash status.sh PHASE STEP "note" "eta"
python - "$@" <<'PY'
import json,sys,time,os
f='status.json'; d=json.load(open(f)) if os.path.exists(f) else {}
d.setdefault('started', time.strftime('%Y-%m-%d %H:%M:%S'))
d.update(phase=sys.argv[1], step=sys.argv[2], note=sys.argv[3], eta=sys.argv[4] if len(sys.argv)>4 else '', updated=time.strftime('%Y-%m-%d %H:%M:%S'))
json.dump(d, open(f,'w'), indent=1, ensure_ascii=False)
PY
