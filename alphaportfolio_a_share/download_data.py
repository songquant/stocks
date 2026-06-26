#!/usr/bin/env python3
"""
AlphaPortfolio A股数据下载脚本 (BaoStock版，完全免费，无需Token)
使用方法：
  C:\Python\Python312\python.exe download_data.py

BaoStock 是免费的A股数据接口，无需注册Token，无需积分。
"""

import sys
import argparse
import time
import logging
from pathlib import Path

# 将项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.fetch_baostock import BaoStockDataFetcher

# 强制 logging 输出到 stdout
if not logging.root.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logging.root.addHandler(handler)
    logging.root.setLevel(logging.INFO)

logger = logging.getLogger(__name__)

START_DATE = "2010-01-01"
END_DATE = "2024-12-31"


def parse_args():
    parser = argparse.ArgumentParser(description='AlphaPortfolio A股数据下载 (BaoStock版，免费)')
    parser.add_argument('--start', type=str, default=START_DATE, help='开始日期 YYYY-MM-DD')
    parser.add_argument('--end', type=str, default=END_DATE, help='结束日期 YYYY-MM-DD')
    parser.add_argument('--index', type=str, default='sh.000300', help='指数代码')
    parser.add_argument('--delay', type=float, default=0.05, help='请求间隔秒数')
    parser.add_argument('--skip-existing', action='store_true', help='跳过已存在文件')
    return parser.parse_args()


def download_data(start_date, end_date, index_code='sh.000300', delay=0.05, skip_existing=False):
    """使用 BaoStock 下载数据"""
    
    fetcher = BaoStockDataFetcher(data_dir='./data/raw')
    raw_dir = Path('./data/raw')
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("AlphaPortfolio A股数据下载 (BaoStock版，免费)")
    logger.info(f"时间范围: {start_date} ~ {end_date}")
    logger.info(f"数据目录: {raw_dir.absolute()}")
    logger.info("=" * 60)
    
    # 1. 获取沪深300成分股
    logger.info("\n[1/3] 获取沪深300成分股...")
    try:
        csi300 = fetcher.get_csi300_constituents()
        stock_codes = csi300['code'].tolist()
        logger.info(f"  ✓ 沪深300成分股: {len(stock_codes)} 只")
    except Exception as e:
        logger.error(f"  ✗ 获取失败: {e}")
        return False
    
    # 2. 下载指数数据
    logger.info(f"\n[2/3] 下载指数数据 ({index_code})...")
    try:
        index_df = fetcher.get_index_daily(index_code, start_date, end_date)
        if not index_df.empty:
            logger.info(f"  ✓ 指数数据: {len(index_df)} 条记录")
    except Exception as e:
        logger.error(f"  ✗ 指数下载失败: {e}")
    
    # 3. 批量下载股票日频数据
    logger.info(f"\n[3/3] 批量下载股票日频数据...")
    success_count = 0
    fail_count = 0
    skip_count = 0
    
    for i, code in enumerate(stock_codes):
        cache_file = raw_dir / f'daily_{code.replace(".", "_")}_{start_date.replace("-", "")}_{end_date.replace("-", "")}.csv'
        if skip_existing and cache_file.exists():
            skip_count += 1
            if skip_count % 20 == 0:
                logger.info(f"  已跳过 {skip_count} 只（缓存存在）")
            continue
        
        try:
            df = fetcher.get_daily_prices(code, start_date, end_date, adjustflag='2')
            if not df.empty:
                success_count += 1
                if success_count % 20 == 0 or i == len(stock_codes) - 1:
                    logger.info(f"  [{i+1}/{len(stock_codes)}] {code} ✓ "
                                f"(成功: {success_count}, 失败: {fail_count})")
            else:
                fail_count += 1
        except KeyboardInterrupt:
            logger.info(f"\n用户中断! 已下载 {success_count} 只, 已跳过 {skip_count}")
            logger.info("重新运行会自动跳过已下载的。")
            return True
        except Exception as e:
            fail_count += 1
            if fail_count % 10 == 0:
                logger.warning(f"  [{i+1}/{len(stock_codes)}] {code} 失败: {str(e)[:60]}")
        
        time.sleep(delay)
    
    logger.info(f"\n{'=' * 60}")
    logger.info("下载完成")
    logger.info(f"  成功: {success_count} 只股票")
    logger.info(f"  失败: {fail_count} 只股票")
    logger.info(f"  跳过: {skip_count} 只股票（已存在）")
    logger.info(f"  数据目录: {raw_dir.absolute()}")
    logger.info(f"\n下一步：运行训练")
    logger.info(f"  C:\\Python\\Python312\\python.exe train.py")
    logger.info(f"{'=' * 60}")
    return True


def main():
    args = parse_args()
    download_data(
        start_date=args.start,
        end_date=args.end,
        index_code=args.index,
        delay=args.delay,
        skip_existing=args.skip_existing
    )
    return 0


if __name__ == '__main__':
    exit(main())
