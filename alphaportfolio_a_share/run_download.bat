@echo off
chcp 65001 >nul
setlocal

set PYTHON="C:\Python\Python312\python.exe"
set SCRIPT_DIR=%~dp0
set TUSHARE_TOKEN=cf5aaa8d0e4fc06e6bd4795ee4b3c9300e8e9727291a44856d45b201

cd /d %SCRIPT_DIR%

echo ==========================================
echo AlphaPortfolio 数据下载
echo Python: %PYTHON%
echo ==========================================
echo.

%PYTHON% download_data.py --token %TUSHARE_TOKEN%

echo.
echo 按任意键退出...
pause >nul
