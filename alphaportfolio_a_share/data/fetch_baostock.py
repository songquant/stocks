import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import baostock as bs
import logging
from typing import List, Dict
from pathlib import Path
import socket
import time
from datetime import datetime

# 设置全局网络超时，防止BaoStock请求无限卡住
socket.setdefaulttimeout(30)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaoStockDataFetcher:
    """BaoStock 数据获取器 - 完全免费，无需Token"""
    
    def __init__(self, data_dir: str = './data/raw'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._login()
    
    def _login(self):
        """登录BaoStock"""
        lg = bs.login()
        if lg.error_code != '0':
            logger.error(f"BaoStock登录失败: {lg.error_msg}")
        else:
            logger.info("BaoStock登录成功")
    
    def logout(self):
        """登出"""
        bs.logout()
    
    def get_csi300_constituents(self, date: str = None) -> pd.DataFrame:
        """获取沪深300成分股，支持历史日期查询
        
        Args:
            date: 'YYYY-MM-DD'，None 则使用当前日期
        """
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        
        cache = self.data_dir / f'csi300_constituents_{date}.csv'
        if cache.exists():
            df = pd.read_csv(cache)
            if 'code' in df.columns:
                return df
        
        for attempt in range(3):
            rs = bs.query_hs300_stocks(date=date)
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            
            df = pd.DataFrame(data_list, columns=rs.fields)
            if not df.empty and 'code' in df.columns:
                df['con_code'] = df['code'].apply(self._format_code)
                df.to_csv(cache, index=False)
                return df
            
            logger.warning(f"查询 {date} 失败或数据为空 (attempt {attempt+1}/3)")
            if attempt < 2:
                time.sleep(2.0)
                bs.logout()
                bs.login()
        
        logger.error(f"查询 {date} 最终失败，返回空 DataFrame")
        return pd.DataFrame(columns=['updateDate', 'code', 'code_name', 'con_code'])
    
    def get_historical_csi300_constituents(self, start_date: str, end_date: str) -> pd.DataFrame:
        """批量获取历史 CSI300 成分股列表（每半年查询一次，填充中间月份）
        
        返回 DataFrame: columns=['month', 'code']
        """
        cache = self.data_dir / f'csi300_historical_{start_date}_{end_date}.csv'
        if cache.exists():
            df = pd.read_csv(cache, parse_dates=['month'])
            if 'code' in df.columns and len(df) > 0:
                df['month'] = pd.to_datetime(df['month']).dt.to_period('M')
                return df
        
        # 只查询每半年：6月和12月（CSI300 成分股每半年调整一次）
        start_year = pd.Timestamp(start_date).year
        end_year = pd.Timestamp(end_date).year
        query_dates = []
        for year in range(start_year, end_year + 1):
            june = f"{year}-06-01"
            dec = f"{year}-12-01"
            if pd.Timestamp(june) >= pd.Timestamp(start_date) and pd.Timestamp(june) <= pd.Timestamp(end_date):
                query_dates.append(june)
            if pd.Timestamp(dec) >= pd.Timestamp(start_date) and pd.Timestamp(dec) <= pd.Timestamp(end_date):
                query_dates.append(dec)
        
        query_dates = sorted(set(query_dates))
        logger.info(f"将查询 {len(query_dates)} 个半年节点: {query_dates[:3]} ... {query_dates[-3:]}")
        
        half_yearly = []
        for i, date_str in enumerate(query_dates):
            for attempt in range(3):
                try:
                    df = self.get_csi300_constituents(date=date_str)
                    if not df.empty and 'code' in df.columns:
                        df['query_date'] = pd.Timestamp(date_str)
                        half_yearly.append(df[['query_date', 'code']])
                        logger.info(f"  {date_str}: {len(df)} 只成分股")
                        break
                    else:
                        raise ValueError("Empty or invalid data")
                except Exception as e:
                    logger.warning(f"{date_str} 失败 (attempt {attempt+1}/3): {e}")
                    if attempt < 2:
                        time.sleep(3.0)
                        bs.logout()
                        bs.login()
                    else:
                        logger.error(f"{date_str} 最终失败")
            time.sleep(1.5)
        
        if not half_yearly:
            return pd.DataFrame(columns=['month', 'code'])
        
        # 合并半年查询结果
        half_df = pd.concat(half_yearly, ignore_index=True)
        half_df['query_date'] = pd.to_datetime(half_df['query_date'])
        
        # 填充到所有月份：每个月使用该月之前最近的半年成分股
        all_months = pd.date_range(start_date, end_date, freq='MS').to_period('M')
        filled = []
        for month in all_months:
            month_ts = month.to_timestamp()
            # 找到 <= month 的最近查询
            valid = half_df[half_df['query_date'] <= month_ts]
            if valid.empty:
                continue
            latest = valid['query_date'].max()
            codes = valid[valid['query_date'] == latest]['code'].unique()
            for code in codes:
                filled.append({'month': str(month), 'code': code})
        
        result = pd.DataFrame(filled)
        if not result.empty:
            result['month'] = pd.to_datetime(result['month']).dt.to_period('M')
        result.to_csv(cache, index=False)
        logger.info(f"历史成分股已保存: {cache}, 共 {len(result)} 行, {len(result['month'].unique())} 个月")
        return result
    
    def get_daily_prices(self, code: str, start_date: str, end_date: str,
                         adjustflag: str = '2') -> pd.DataFrame:
        """获取日频数据
        
        Args:
            code: BaoStock格式, e.g. 'sh.600000' 或 'sz.000001'
            start_date: 'YYYY-MM-DD'
            end_date: 'YYYY-MM-DD'
            adjustflag: '2'=前复权, '3'=后复权, '1'=不复权
        """
        cache = self.data_dir / f'daily_{code.replace(".", "_")}_{start_date.replace("-", "")}_{end_date.replace("-", "")}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['date'])
        
        bs_code = self._to_bs_code(code)
        
        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg",
            start_date=start_date, end_date=end_date,
            frequency="d", adjustflag=adjustflag
        )
        
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        
        df = pd.DataFrame(data_list, columns=rs.fields)
        if df.empty:
            return pd.DataFrame()
        
        numeric_cols = ['open', 'high', 'low', 'close', 'preclose', 'volume', 'amount', 'turn', 'pctChg']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df['date'] = pd.to_datetime(df['date'])
        df.to_csv(cache, index=False)
        return df
    
    def get_daily_prices_multi(self, codes: List[str], start_date: str, end_date: str,
                                adjustflag: str = '2') -> Dict[str, pd.DataFrame]:
        """批量获取多股票日频数据"""
        results = {}
        for i, code in enumerate(codes):
            try:
                df = self.get_daily_prices(code, start_date, end_date, adjustflag)
                if not df.empty:
                    results[code] = df
                if (i + 1) % 50 == 0:
                    logger.info(f"  已下载 {i+1}/{len(codes)} 只股票")
            except Exception as e:
                logger.warning(f"{code} 下载失败: {e}")
        return results
    
    def get_index_daily(self, code: str = 'sh.000300', 
                        start_date: str = '2010-01-01', 
                        end_date: str = '2024-12-31') -> pd.DataFrame:
        """获取指数日频数据"""
        cache = self.data_dir / f'index_{code.replace(".", "_")}_{start_date.replace("-", "")}_{end_date.replace("-", "")}.csv'
        if cache.exists():
            return pd.read_csv(cache, parse_dates=['date'])
        
        rs = bs.query_history_k_data_plus(
            code,
            "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg",
            start_date=start_date, end_date=end_date,
            frequency="d", adjustflag="2"
        )
        
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        
        df = pd.DataFrame(data_list, columns=rs.fields)
        if df.empty:
            return pd.DataFrame()
        
        numeric_cols = ['open', 'high', 'low', 'close', 'preclose', 'volume', 'amount', 'turn', 'pctChg']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df['date'] = pd.to_datetime(df['date'])
        df.to_csv(cache, index=False)
        return df
    
    @staticmethod
    def _to_bs_code(code: str) -> str:
        """将代码转换为BaoStock格式"""
        if '.' in code and not code.startswith('sh.') and not code.startswith('sz.'):
            parts = code.split('.')
            return f"{parts[1].lower()}.{parts[0]}"
        return code
    
    @staticmethod
    def _format_code(code: str) -> str:
        """转换为Tushare格式"""
        if code.startswith('sh.'):
            return f"{code[3:]}.SH"
        elif code.startswith('sz.'):
            return f"{code[3:]}.SZ"
        return code
    
    def get_trade_dates(self, start_date: str, end_date: str) -> pd.DataFrame:
        """获取交易日历"""
        rs = bs.query_trade_dates(start_date=start_date, end_date=end_date)
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        df = pd.DataFrame(data_list, columns=rs.fields)
        df['calendar_date'] = pd.to_datetime(df['calendar_date'])
        return df
