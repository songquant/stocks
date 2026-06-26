"""
数据获取模块 - Tushare 版本
在项目根目录运行：python3 -c "from data.fetch_tushare import TushareDataFetcher"
"""

import sys
from pathlib import Path
# 将项目根目录加入 sys.path（兼容直接运行子目录文件）
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import tushare as ts
from typing import List, Optional, Dict
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TushareDataFetcher:
    """Tushare 数据获取器"""
    
    def __init__(self, token: str, data_dir: str = './data/raw'):
        self.pro = ts.pro_api(token)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def get_stock_list(self, exchange: str = 'SSE,SZSE') -> pd.DataFrame:
        """获取股票列表"""
        cache = self.data_dir / 'stock_list.csv'
        if cache.exists():
            return pd.read_csv(cache)
        
        df = self.pro.stock_basic(exchange=exchange, list_status='L')
        df.to_csv(cache, index=False)
        return df
    
    def get_csi300_constituents(self, trade_date: Optional[str] = None) -> pd.DataFrame:
        """获取沪深300成分股"""
        if trade_date is None:
            trade_date = self.pro.trade_cal(exchange='SSE', is_open='1', 
                                            start_date='20240101', 
                                            end_date='20241231')['cal_date'].iloc[-1]
        
        df = self.pro.index_weight(index_code='000300.SH', trade_date=trade_date)
        return df
    
    def get_daily_prices(self, ts_code: str, start_date: str, end_date: str,
                         adj: str = 'qfq') -> pd.DataFrame:
        """获取日频行情（前复权）"""
        cache = self.data_dir / f'daily_{ts_code}_{start_date}_{end_date}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['trade_date'])
        
        # 获取复权因子
        adj_df = pd.DataFrame()
        if adj == 'qfq':
            adj_df = self.pro.adj_factor(ts_code=ts_code, start_date=start_date, end_date=end_date)
        
        df = self.pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df.empty:
            return pd.DataFrame()
        
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        
        # 应用复权
        if adj == 'qfq' and not adj_df.empty:
            adj_df['trade_date'] = pd.to_datetime(adj_df['trade_date'])
            df = df.merge(adj_df[['trade_date', 'adj_factor']], on='trade_date', how='left')
            for col in ['open', 'high', 'low', 'close']:
                df[col] = df[col] * df['adj_factor']
        
        df.to_csv(cache, index=False)
        return df
    
    def get_daily_prices_multi(self, ts_codes: List[str], start_date: str, end_date: str,
                                adj: str = 'qfq') -> Dict[str, pd.DataFrame]:
        """批量获取多股票日频数据"""
        results = {}
        for code in ts_codes:
            try:
                df = self.get_daily_prices(code, start_date, end_date, adj)
                if not df.empty:
                    results[code] = df
                time.sleep(0.05)
            except Exception as e:
                logger.warning(f"Failed to fetch {code}: {e}")
        return results
    
    def get_fina_indicator(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取财务指标（TTM）"""
        cache = self.data_dir / f'fina_{ts_code}_{start_date}_{end_date}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['end_date'])
        
        df = self.pro.fina_indicator(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df.empty:
            return pd.DataFrame()
        
        df['end_date'] = pd.to_datetime(df['end_date'])
        df.to_csv(cache, index=False)
        return df
    
    def get_income(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取利润表"""
        cache = self.data_dir / f'income_{ts_code}_{start_date}_{end_date}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['end_date'])
        
        df = self.pro.income(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df.empty:
            return pd.DataFrame()
        
        df['end_date'] = pd.to_datetime(df['end_date'])
        df.to_csv(cache, index=False)
        return df
    
    def get_balancesheet(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取资产负债表"""
        cache = self.data_dir / f'bs_{ts_code}_{start_date}_{end_date}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['end_date'])
        
        df = self.pro.balancesheet(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df.empty:
            return pd.DataFrame()
        
        df['end_date'] = pd.to_datetime(df['end_date'])
        df.to_csv(cache, index=False)
        return df
    
    def get_cashflow(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取现金流量表"""
        cache = self.data_dir / f'cf_{ts_code}_{start_date}_{end_date}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['end_date'])
        
        df = self.pro.cashflow(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df.empty:
            return pd.DataFrame()
        
        df['end_date'] = pd.to_datetime(df['end_date'])
        df.to_csv(cache, index=False)
        return df
    
    def get_index_daily(self, ts_code: str = '000300.SH', 
                        start_date: str = '20100101', end_date: str = '20241231') -> pd.DataFrame:
        """获取指数日频数据"""
        cache = self.data_dir / f'index_{ts_code}_{start_date}_{end_date}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['trade_date'])
        
        df = self.pro.index_daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        df.to_csv(cache, index=False)
        return df
    
    def get_daily_basic(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取每日指标（换手率、市值、PE、PB等）"""
        cache = self.data_dir / f'daily_basic_{ts_code}_{start_date}_{end_date}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['trade_date'])
        
        df = self.pro.daily_basic(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df.empty:
            return pd.DataFrame()
        
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        df.to_csv(cache, index=False)
        return df
    
    def get_trade_calendar(self, exchange: str = 'SSE', 
                           start_date: str = '20100101', 
                           end_date: str = '20241231') -> pd.DataFrame:
        """获取交易日历"""
        df = self.pro.trade_cal(exchange=exchange, start_date=start_date, end_date=end_date)
        df['cal_date'] = pd.to_datetime(df['cal_date'])
        return df
    
    def get_all_month_ends(self, start_date: str, end_date: str) -> List[str]:
        """获取所有月末交易日"""
        cal = self.get_trade_calendar(start_date=start_date, end_date=end_date)
        cal = cal[cal['is_open'] == '1']
        cal['month'] = cal['cal_date'].dt.to_period('M')
        month_ends = cal.groupby('month')['cal_date'].max().dt.strftime('%Y%m%d').tolist()
        return month_ends
