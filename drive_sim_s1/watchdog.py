"""s1 watchdog: every 60 s refresh status.json 'watch' (newest file change under logs/ data/, last log lines, GPU) and set a warning if
nothing changed for 20 min while the pipeline is not finished. Stops itself when status phase is DONE/FAILED (after one last write).
python watchdog.py   (run in the background; pid in logs/watchdog.pid)"""
import glob, json, os, subprocess, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
open('logs/watchdog.pid', 'w').write(str(os.getpid()))
while True:
    fs = [f for f in glob.glob('logs/*') + glob.glob('data/*') + glob.glob('data/eval_s/*') if os.path.isfile(f) and 'watchdog' not in f]
    newest = max(fs, key=os.path.getmtime) if fs else None; age = time.time() - os.path.getmtime(newest) if newest else 0
    try:
        s = json.load(open('status.json', encoding='utf-8'))
    except Exception:
        time.sleep(5); continue
    lg = s.get('latest_log') or 'logs/pipe_s1.txt'
    tail = open(lg, encoding='utf-8', errors='replace').read().splitlines()[-8:] if os.path.exists(lg) else []
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        gpu = f'err {e}'
    done = s.get('phase') in ('DONE', 'FAILED')
    s['watch'] = dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), newest_file=newest, idle_min=round(age / 60, 1), gpu_util_temp_power_mem=gpu, log_tail=tail)
    if age > 20 * 60 and not done:
        s['warning'] = f'{time.strftime("%H:%M:%S")} 경고: {age / 60:.0f} 분 동안 logs/data 파일 변화 없음 (멈춤 의심). 최신 파일 {newest}'
    elif 'warning' in s and age < 60:
        s['warning_cleared'] = s.pop('warning')
    json.dump(s, open('status.json.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace('status.json.tmp', 'status.json')
    if done:
        break
    time.sleep(60)
