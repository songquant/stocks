@echo off
chcp 65001 >nul
setlocal

set PYTHON="C:\Python\Python312\python.exe"
set SCRIPT_DIR=%~dp0
set TUSHARE_TOKEN=cf5aaa8d0e4fc06e6bd4795ee4b3c9300e8e9727291a44856d45b201

cd /d %SCRIPT_DIR%

echo ==========================================
echo AlphaPortfolio A股实验 - 一键运行
echo ==========================================
echo.

REM 1. 数据下载
echo [1/3] 下载数据...
%PYTHON% download_data.py --token %TUSHARE_TOKEN%
if errorlevel 1 (
    echo 数据下载失败！
    pause
    exit /b 1
)
echo.

REM 2. 模型训练
echo [2/3] 训练模型...
%PYTHON% train.py --token %TUSHARE_TOKEN%
if errorlevel 1 (
    echo 训练失败！
    pause
    exit /b 1
)
echo.

REM 3. 回测评估
echo [3/3] 回测评估...
%PYTHON% backtest.py --token %TUSHARE_TOKEN%
if errorlevel 1 (
    echo 回测失败！
    pause
    exit /b 1
)

echo.
echo ==========================================
echo 全部完成！结果保存在 ./results/ 目录
echo ==========================================
pause
