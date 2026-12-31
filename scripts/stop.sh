#!/usr/bin/env bash
# 停止正在运行的 AI Song Studio
mapfile -t pids < <(ps -eo pid,args | awk '/[p]ython -m songstudio/{print $1}')
if [ ${#pids[@]} -eq 0 ]; then echo "not running"; exit 0; fi
kill "${pids[@]}" && echo "stopped: ${pids[*]}"
