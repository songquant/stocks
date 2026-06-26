#!/usr/bin/env python3
"""
BaoStock 数据下载 - 健壮版（带超时、缓存、重试）
用法: C:\Python\Python312\python.exe simple_download.py
"""

import sys
import time
import os
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(line_buffering=True)

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.fetch_baostock import BaoStockDataFetcher

START = "2010-01-01"
END = "2024-12-31"
CACHE_DIR = Path("./data/raw")

def main():
    print("=" * 60)
    print("AlphaPortfolio 数据下载 (BaoStock版，健壮版)")
    print("=" * 60)
    print(f"时间范围: {START} ~ {END}")
    print("提示: 如果卡住，请按 Ctrl+C 中断，重新运行会自动跳过已下载的")
    print()
    
    print("[1/3] 初始化 BaoStock...")
    fetcher = BaoStockDataFetcher(data_dir=str(CACHE_DIR))
    print("  ✓ 初始化成功")
    print()
    
    print("[2/3] 获取沪深300成分股...")
    try:
        csi300 = fetcher.get_csi300_constituents()
        stock_codes = csi300['code'].tolist()
        print(f"  ✓ 沪深300成分股: {len(stock_codes)} 只")
    except Exception as e:
        print(f"  ✗ 获取失败: {e}")
        return 1
    print()
    
    # 3. 下载日频数据（带缓存检查）
    print("[3/3] 批量下载日频数据...")
    success = 0
    fail = 0
    skip = 0
    
    for i, code in enumerate(stock_codes):
        # 检查缓存是否已存在
        cache_file = CACHE_DIR / f'daily_{code.replace(".", "_")}_{START.replace("-", "")}_{END.replace("-", "")}.csv'
        if cache_file.exists():
            skip += 1
            if skip % 20 == 0:
                print(f"  跳过 {skip} 只已存在...")
            continue
        
        start_time = time.time()
        try:
            df = fetcher.get_daily_prices(code, START, END, adjustflag='2')
            elapsed = time.time() - start_time
            
            if not df.empty:
                success += 1
                if success % 20 == 0 or i == len(stock_codes) - 1:
                    print(f"  [{i+1}/{len(stock_codes)}] {code} ✓ {elapsed:.1f}s "
                          f"(成功: {success}, 失败: {fail}, 跳过: {skip})")
            else:
                fail += 1
                print(f"  [{i+1}/{len(stock_codes)}] {code} ✗ 空数据")
                
        except KeyboardInterrupt:
            print(f"\n\n用户中断! 已下载: {success} 只, 跳过: {skip}")
            print(f"重新运行会自动跳过已下载的。")
            return 0
        except Exception as e:
            fail += 1
            elapsed = time.time() - start_time
            print(f"  [{i+1}/{len(stock_codes)}] {code} ✗ {str(e)[:60]} ({elapsed:.1f}s)")
        
        time.sleep(0.05)  # 避免请求过快
    
    print()
    print("[4/4] 下载沪深300指数数据...")
    try:
        index_df = fetcher.get_index_daily('sh.000300', START, END)
        print(f"  ✓ 指数数据: {len(index_df)} 条记录")
    except Exception as e:
        print(f"  ✗ 指数下载失败: {e}")
    
    print()
    print("=" * 60)
    print("下载完成")
    print(f"  成功: {success} 只股票")
    print(f"  失败: {fail} 只股票")
    print(f"  跳过: {skip} 只股票（已存在）")
    print(f"  数据目录: {CACHE_DIR.absolute()}")
    print("=" * 60)
    print()
    print("下一步: 运行 train.py 进行训练")
    return 0

if __name__ == '__main__':
    sys.exit(main())
