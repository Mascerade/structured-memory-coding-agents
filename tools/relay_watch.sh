#!/bin/bash
# Keep the laptop relay (box 172.17.0.1:30000 -> laptop -> cluster node:30000) alive during runs.
# Adapted from assignment5/starter_code/tools/watch_run.sh.
#
#   nohup tools/relay_watch.sh >> results/relay.log 2>&1 &
#
# Every 30 s: check the laptop end and the box end of the relay. After 2 failed checks: if the
# laptop is offline, wait (do not reopen); otherwise clear stale ends (local ssh, the box's
# sshd-session holding :30000) and reopen with gpu.sh tunnel. Every state change is one log line,
# so results/relay.log is the record of endpoint outages used by the rerun rule.
# Stops when ~/.fp_relay_stop exists.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
GPU="$HERE/../assignment5/starter_code/tools/gpu.sh"
BOXSH="$HERE/tools/box.sh"
key=$(ssh -o ConnectTimeout=15 cs2680 cat a4/serve.key 2>/dev/null)
fails=0; state=ok
echo "$(date '+%F %T') relay_watch start"
while [ ! -f "$HOME/.fp_relay_stop" ]; do
  lap=$(curl -s -m 15 -H "Authorization: Bearer $key" http://127.0.0.1:30000/v1/models 2>/dev/null | grep -c cs2680-model)
  box=$("$BOXSH" run 'curl -s -m 15 -H "Authorization: Bearer $(cat .serve_key)" http://172.17.0.1:30000/v1/models' 2>/dev/null | grep -c cs2680-model)
  if [ "$lap" -ge 1 ] && [ "$box" -ge 1 ]; then
    [ "$state" != ok ] && echo "$(date '+%F %T') relay healthy again"
    fails=0; state=ok
  else
    fails=$((fails+1))
    [ $fails -eq 1 ] && echo "$(date '+%F %T') check failed (laptop=$lap box=$box)"
    if [ $fails -ge 2 ]; then
      if ! ping -c 1 -t 5 8.8.8.8 >/dev/null 2>&1; then
        [ "$state" != netdown ] && echo "$(date '+%F %T') laptop network down: waiting"
        state=netdown
      else
        echo "$(date '+%F %T') relay down ($fails checks): clearing stale ends and reopening"
        pkill -f "SetEnv=TUN=cs2680-a4-tunnel"
        "$BOXSH" run 'p=$(sudo ss -ltnpH "sport = :30000" | grep -o "pid=[0-9]*" | cut -d= -f2 | sort -u); [ -n "$p" ] && sudo kill $p; true' >/dev/null 2>&1
        (cd "$(dirname "$GPU")/.." && "$GPU" tunnel > /tmp/fp_tunnel_reopen.out 2>&1 < /dev/null)
        grep -o "<- [a-z ]* OK" /tmp/fp_tunnel_reopen.out | tr '\n' ' '; echo
        state=reopened; fails=0
      fi
    fi
  fi
  sleep 30
done
echo "$(date '+%F %T') relay_watch stop"
