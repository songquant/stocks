@echo off
echo ==========================================
echo 检查 Python 环境
echo ==========================================
echo.

REM 检查 Python 312
echo [1] 检查 C:\Python\Python312\python.exe...
if exist "C:\Python\Python312\python.exe" (
    echo   ✓ 存在
    "C:\Python\Python312\python.exe" --version
) else (
    echo   ✗ 不存在
)
echo.

REM 检查 python 命令
echo [2] 检查 python 命令...
python --version 2>nul && echo   ✓ 可用 || echo   ✗ 不可用
echo.

REM 检查 python3 命令
echo [3] 检查 python3 命令...
python3 --version 2>nul && echo   ✓ 可用 || echo   ✗ 不可用
echo.

REM 检查 py 命令
echo [4] 检查 py 命令...
py --version 2>nul && echo   ✓ 可用 || echo   ✗ 不可用
echo.

REM 检查 pip
echo [5] 检查 pip...
python -m pip --version 2>nul && echo   ✓ 可用 || echo   ✗ 不可用
echo.

REM 检查必需包
echo [6] 检查必需包...
python -c "import tushare; print('  ✓ tushare:', tushare.__version__)" 2>nul || echo   ✗ tushare 未安装
python -c "import torch; print('  ✓ torch:', torch.__version__)" 2>nul || echo   ✗ torch 未安装
python -c "import pandas; print('  ✓ pandas: OK')" 2>nul || echo   ✗ pandas 未安装
python -c "import numpy; print('  ✓ numpy: OK')" 2>nul || echo   ✗ numpy 未安装
python -c "import matplotlib; print('  ✓ matplotlib: OK')" 2>nul || echo   ✗ matplotlib 未安装

echo.
echo ==========================================
pause