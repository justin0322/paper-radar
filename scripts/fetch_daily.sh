#!/usr/bin/env bash
# 舊的排程入口，保留相容：已註冊的 Windows 排程仍指向這支，轉給 daily.sh。
exec "$(dirname "$(readlink -f "$0")")/daily.sh" "$@"
