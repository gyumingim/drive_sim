"""night/status.json writer.
  python night/status.py set <cycle> <phase> <eta HH:MM> <log path> "<note>"   -> sets phase (keeps 'started' of the cycle)
  python night/status.py beat <pid>      -> every 60 s refresh last_update + log age + whether <pid> (pipeline) is alive; exits when it dies
"""
import sys, os, json, time, subprocess

P = 'night/status.json'


def load():
    try:
        return json.load(open(P, encoding='utf-8'))
    except Exception:
        return {}


def save(s):
    s['last_update'] = time.strftime('%Y-%m-%d %H:%M:%S')
    lg = s.get('log')
    if lg and os.path.exists(lg):
        s['log_age_s'] = int(time.time() - os.path.getmtime(lg))
    tmp = P + '.tmp'
    json.dump(s, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace(tmp, P)


def alive(pid):
    out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}'], capture_output=True, text=True).stdout
    return str(pid) in out


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'set':
        cyc, phase, eta, log, note = sys.argv[2:7]
        s = load()
        if str(s.get('cycle')) != cyc:
            s['started'] = time.strftime('%Y-%m-%d %H:%M:%S')
        s.update(cycle=int(cyc), phase=phase, eta=eta, log=log, note=note, phase_started=time.strftime('%H:%M:%S'))
        save(s)
    elif cmd == 'beat':
        pid = int(sys.argv[2])
        while True:
            s = load(); ok = alive(pid); s['pipeline_alive'] = ok; save(s)
            if not ok:
                break
            time.sleep(60)
