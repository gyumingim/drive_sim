# sourced: nfree MYNAME -> eval procs this pipe may use now (16 cores; training 6 threads each; other eval pipe's procs from logs/procs_*.txt)
nfree() {
  local nt=$(ps -ef | grep "train_s.py" | grep -v grep | grep -v " --dry" | wc -l)
  local other=0; for f in logs/procs_*.txt; do [ -f "$f" ] && [ "$f" != "logs/procs_$1.txt" ] && other=$((other + $(cat $f))); done
  local p=$((16 - 6 * nt - other)); [ $p -lt 3 ] && p=3; [ $p -gt 14 ] && p=14; echo $p > logs/procs_$1.txt; echo $p
}
