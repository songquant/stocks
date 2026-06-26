#!/usr/bin/env python3
"""
训练启动器：在独立进程中启动 train.py，并将输出重定向到日志文件。
用法: python launcher.py
"""
import subprocess
import sys
from pathlib import Path
import datetime

SCRIPT_DIR = Path(__file__).parent.resolve()
PYTHON = Path("C:/Python/Python312/python.exe")
TRAIN_SCRIPT = SCRIPT_DIR / "train.py"
BACKTEST_SCRIPT = SCRIPT_DIR / "backtest.py"

def run_train():
    log_file = SCRIPT_DIR / f"train_auto_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    print(f"[Launcher] 启动训练，日志: {log_file}")
    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            [str(PYTHON), str(TRAIN_SCRIPT), "--epochs", "30", "--device", "cpu"],
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=str(SCRIPT_DIR),
            creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
        )
    print(f"[Launcher] 训练进程 PID: {proc.pid}")
    print(f"[Launcher] 请查看日志文件跟踪进度: {log_file}")
    return proc

def run_backtest():
    log_file = SCRIPT_DIR / f"backtest_auto_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    print(f"[Launcher] 启动回测，日志: {log_file}")
    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            [str(PYTHON), str(BACKTEST_SCRIPT), "--device", "cpu"],
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=str(SCRIPT_DIR),
            creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
        )
    print(f"[Launcher] 回测进程 PID: {proc.pid}")
    print(f"[Launcher] 请查看日志文件跟踪进度: {log_file}")
    return proc

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "backtest", "both"], default="both")
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        train_proc = run_train()
    if args.mode in ("backtest", "both"):
        backtest_proc = run_backtest()

    print("\n[Launcher] 进程已在后台启动，可关闭此窗口。")
    print("[Launcher] 运行完成后，查看 results/checkpoints/ 和 results/reports/ 获取结果。")
