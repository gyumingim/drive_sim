"""every 2 min: refresh status.json log tail, idle time of the latest log, free RAM; warn if the log is idle > 20 min while not DONE/FAILED.
python watch.py (loops until status phase is DONE)"""
import json, os, time, subprocess
os.chdir(os.path.dirname(os.path.abspath(__file__)))
while True:
    try:
        s = json.load(open('status.json', encoding='utf-8'))
        lg = s.get('latest_log')
        idle = None
        if lg and os.path.exists(lg):
            s['log_tail'] = open(lg, encoding='utf-8', errors='replace').read().splitlines()[-25:]
            idle = round((time.time() - os.path.getmtime(lg)) / 60, 1)
        try:
            o = subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory'], capture_output=True, text=True, timeout=60).stdout.strip()
            ram = round(int(o) / 1024 / 1024, 1)
        except Exception:
            ram = None
        s['watch'] = dict(at=time.strftime('%H:%M:%S'), idle_min=idle, free_ram_gb=ram)
        if s.get('phase') not in ('DONE', 'FAILED') and idle is not None and idle > 20:
            s['warning'] = f'로그가 {idle} 분째 안 바뀜 — 멈췄는지 확인 필요 ({time.strftime("%H:%M")})'
        elif s.get('warning', '').startswith('로그가'):
            s.pop('warning')
        if ram is not None and ram < 4:
            s['warning'] = f'RAM 부족 위험: 남은 RAM {ram} GB'
        json.dump(s, open('status.json.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace('status.json.tmp', 'status.json')
        if s.get('phase') == 'DONE':
            break
    except Exception as e:
        print('watch error', e, flush=True)
    time.sleep(120)
