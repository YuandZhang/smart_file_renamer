#!/bin/bash

# 停止旧进程
echo "正在停止旧进程..."
pkill -f "smart_file_renamer.py"
sleep 2

# 清理旧数据库
echo "清理旧数据库..."
rm -rf ./db_renamer

# 启动新进程
echo "启动文件重命名系统..."
python smart_file_renamer.py

echo "系统已启动在 http://0.0.0.0:7861"
