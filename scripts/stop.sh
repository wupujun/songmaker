#!/usr/bin/env bash
# 停止正在运行的 AI Song Studio
pids=$(ps -eo pid,args | awk '/[p]ython -m songstudio/{print $1}')
[ -n "$pids" ] && kill $pids && echo "stopped: $pids" || echo "not running"
