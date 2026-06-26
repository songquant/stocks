@echo off
echo ==========================================
echo 安装 baostock (BaoStock 数据接口)
echo ==========================================
echo.

"C:\Python\Python312\python.exe" -m pip install baostock pandas numpy torch matplotlib seaborn -i https://pypi.tuna.tsinghua.edu.cn/simple

echo.
echo 安装完成！
pause