@echo off
chcp 65001 >nul
echo ==========================================
echo AlphaPortfolio 回测 (使用最新训练模型)
echo Python: C:\Python\Python312\python.exe
echo ==========================================
echo.
CD /D "E:\data-ext\all_shiyan\alphaportfolio_a_share"
"C:\Python\Python312\python.exe" backtest.py --device cpu
echo.
echo 回测完成！
echo 结果保存在 results\reports\ 目录
echo.
pause
