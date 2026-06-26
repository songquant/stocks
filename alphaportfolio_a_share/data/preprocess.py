"""
数据预处理与特征工程模块
"""
import pandas as pd
import numpy as np
import warnings
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """特征工程：从原始日频数据构建模型输入特征"""
    
    def __init__(self, feature_names=None, sequence_length=12,
                 fillna_method='forward_then_median', outlier_clip=5.0,
                 normalize_method='zscore'):
        self.feature_names = feature_names or [
            'ret_m1', 'mom_3m', 'mom_6m', 'mom_12m', 'volatility_12m', 'max_ret_daily',
            'ep_ttm', 'bp', 'sp_ttm', 'dp',
            'roe', 'roa', 'gross_profit_margin', 'net_profit_margin', 'asset_turnover',
            'asset_growth', 'revenue_growth', 'capex_to_asset', 'inv_to_asset',
            'turnover_1m', 'turnover_12m', 'amihud', 'log_market_cap',
            'market_volatility',
        ]
        self.sequence_length = sequence_length
        self.fillna_method = fillna_method
        self.outlier_clip = outlier_clip
        self.normalize_method = normalize_method
        self._index_daily = None

    def compute_features(self, df_daily, df_monthly):
        """主入口：计算特征并返回面板数据"""
        return self._build_panel_data(df_daily, df_monthly)

    def build_feature_panel(self, df_daily, df_monthly=None):
        """
        构建特征面板。兼容两种调用方式：
          1. build_feature_panel(all_daily_df, monthly_df)  -- 直接传入DataFrame
          2. build_feature_panel(stock_data_dict, index_daily)  -- train.py的调用方式
        """
        # 兼容 train.py 的调用方式：build_feature_panel(stock_data_dict, index_daily)
        if isinstance(df_daily, dict):
            stock_data_dict = df_daily
            index_daily = df_monthly
            
            # 提取每只股票的 DataFrame
            daily_frames = []
            for code, stock_data in stock_data_dict.items():
                if isinstance(stock_data, pd.DataFrame):
                    df = stock_data.copy()
                elif isinstance(stock_data, dict):
                    for key in ['kline', 'daily', 'df', 'data']:
                        if key in stock_data and isinstance(stock_data[key], pd.DataFrame):
                            df = stock_data[key].copy()
                            break
                    else:
                        logger.warning(f"跳过 {code}: 无法找到 DataFrame")
                        continue
                else:
                    logger.warning(f"跳过 {code}: 未知类型 {type(stock_data)}")
                    continue
                
                df = df.assign(code=code)
                daily_frames.append(df)
            
            df_daily = pd.concat(daily_frames, ignore_index=True)
            
            # 兼容 BaoStock 的 trade_date 和通用 date
            if 'date' in df_daily.columns:
                df_daily['date'] = pd.to_datetime(df_daily['date'])
            elif 'trade_date' in df_daily.columns:
                df_daily['date'] = pd.to_datetime(df_daily['trade_date'])
            else:
                logger.error(f"找不到日期列，可用列: {list(df_daily.columns)}")
                raise KeyError("找不到日期列（date 或 trade_date）")
            
            df_daily['month'] = df_daily['date'].dt.to_period('M')
            
            # 构建月度数据（取月末最后一条）
            df_monthly = df_daily.sort_values(['code', 'date']).groupby(['code', 'month']).tail(1).copy()
            
            # 保存指数数据
            self._index_daily = index_daily
        
        # 确保 df_monthly 有 month 列
        if 'month' not in df_monthly.columns:
            if 'date' in df_monthly.columns:
                df_monthly['date'] = pd.to_datetime(df_monthly['date'])
                df_monthly['month'] = df_monthly['date'].dt.to_period('M')
            elif 'trade_date' in df_monthly.columns:
                df_monthly['trade_date'] = pd.to_datetime(df_monthly['trade_date'])
                df_monthly['month'] = df_monthly['trade_date'].dt.to_period('M')
        
        return self.compute_features(df_daily, df_monthly)

    def _build_panel_data(self, df_daily, df_monthly):
        """
        构建特征面板数据
        
        对每只股票，计算月度特征，并回填到月度数据框中
        """
        df_daily = df_daily.copy()
        df_monthly = df_monthly.copy()
        
        # 确保日期列正确
        df_daily['date'] = pd.to_datetime(df_daily['date'])
        df_monthly['date'] = pd.to_datetime(df_monthly['date'])
        df_monthly['month'] = df_monthly['month'] if 'month' in df_monthly.columns else df_monthly['date'].dt.to_period('M')
        
        monthly_data = df_monthly.sort_values(['code', 'month']).copy()
        
        # 初始化特征列
        for feat in self.feature_names:
            monthly_data[feat] = np.nan
        
        # 计算市场波动率（基于指数数据）
        if self._index_daily is not None and len(self._index_daily) > 0:
            idx_df = self._index_daily.copy()
            idx_df['date'] = pd.to_datetime(idx_df['date'] if 'date' in idx_df.columns else idx_df['trade_date'])
            idx_df['month'] = idx_df['date'].dt.to_period('M')
            idx_df['ret'] = idx_df['close'].pct_change()
            market_vol = idx_df.groupby('month')['ret'].std().reset_index()
            market_vol.columns = ['month', 'market_volatility']
            monthly_data = monthly_data.merge(market_vol, on='month', how='left')
        else:
            monthly_data['market_volatility'] = np.nan
        
        # 遍历每只股票计算特征
        for code, group in tqdm(monthly_data.groupby('code'), desc="计算个股特征"):
            daily = df_daily[df_daily['code'] == code].sort_values('date')
            if len(daily) < 30:  # 数据不足，跳过
                continue
            
            for idx, row in group.iterrows():
                month = row['month']
                month_end = month.end_time
                month_start = month.start_time
                
                # 当月日频数据
                month_daily = daily[(daily['date'] >= month_start) & (daily['date'] <= month_end)]
                
                # 上月末日期（用于计算上月回报）
                prev_month = month - 1
                prev_month_end = prev_month.end_time
                prev_month_data = daily[daily['date'] <= prev_month_end]
                
                # 过去12个月数据
                past_12m = daily[daily['date'] >= (month_start - pd.DateOffset(months=12))]
                past_3m = daily[daily['date'] >= (month_start - pd.DateOffset(months=3))]
                past_6m = daily[daily['date'] >= (month_start - pd.DateOffset(months=6))]
                
                # 3. 12个月波动率
                if len(past_3m) >= 2:
                    # 保留：mom_3m 将在循环结束后统一用月末价格计算
                    pass
                
                if len(past_6m) >= 2:
                    pass
                
                if len(past_12m) >= 2:
                    pass
                
                # 3. 12个月波动率
                if len(past_12m) >= 2:
                    rets = past_12m['close'].pct_change().dropna()
                    if len(rets) > 0:
                        monthly_data.loc[idx, 'volatility_12m'] = rets.std()
                
                # 4. 当月最大日收益
                if len(month_daily) > 0:
                    daily_rets = month_daily['close'].pct_change().dropna()
                    if len(daily_rets) > 0:
                        monthly_data.loc[idx, 'max_ret_daily'] = daily_rets.max()
                
                # 5. 估值指标（使用月度数据中的 pe, pb, ps, dv_ratio）
                if 'pe_ttm' in monthly_data.columns and pd.notna(row.get('pe_ttm')):
                    monthly_data.loc[idx, 'ep_ttm'] = 1.0 / row['pe_ttm']
                if 'pb' in monthly_data.columns and pd.notna(row.get('pb')):
                    monthly_data.loc[idx, 'bp'] = 1.0 / row['pb']
                if 'ps_ttm' in monthly_data.columns and pd.notna(row.get('ps_ttm')):
                    monthly_data.loc[idx, 'sp_ttm'] = 1.0 / row['ps_ttm']
                if 'dv_ratio' in monthly_data.columns and pd.notna(row.get('dv_ratio')):
                    monthly_data.loc[idx, 'dp'] = row['dv_ratio'] / 100.0
                
                # 6. 财务指标（使用月度数据中的字段）
                for fin_col, feat_col in [
                    ('roe', 'roe'), ('roa', 'roa'),
                    ('gross_profit_margin', 'gross_profit_margin'),
                    ('net_profit_margin', 'net_profit_margin'),
                    ('asset_turnover', 'asset_turnover'),
                ]:
                    if fin_col in monthly_data.columns and pd.notna(row.get(fin_col)):
                        monthly_data.loc[idx, feat_col] = row[fin_col]
                
                # 7. 增长率指标
                if 'asset_growth' in monthly_data.columns and pd.notna(row.get('asset_growth')):
                    monthly_data.loc[idx, 'asset_growth'] = row['asset_growth']
                if 'revenue_growth' in monthly_data.columns and pd.notna(row.get('revenue_growth')):
                    monthly_data.loc[idx, 'revenue_growth'] = row['revenue_growth']
                
                # 8. 资本支出和存货占比（简化为0，需要更详细数据）
                monthly_data.loc[idx, 'capex_to_asset'] = 0.0
                monthly_data.loc[idx, 'inv_to_asset'] = 0.0
                
                # 9. 流动性指标
                if len(month_daily) > 0 and 'volume' in month_daily.columns and 'amount' in month_daily.columns:
                    avg_vol = month_daily['volume'].mean()
                    avg_amt = month_daily['amount'].mean()
                    avg_close = month_daily['close'].mean()
                    if avg_amt > 0:
                        monthly_data.loc[idx, 'turnover_1m'] = avg_vol / (avg_amt / avg_close + 1e-8) if avg_close > 0 else 0
                        monthly_data.loc[idx, 'amihud'] = abs(month_daily['close'].pct_change().mean()) / (avg_amt + 1e-8)
                
                if len(past_12m) > 0 and 'volume' in past_12m.columns and 'amount' in past_12m.columns:
                    avg_vol_12m = past_12m['volume'].mean()
                    avg_amt_12m = past_12m['amount'].mean()
                    avg_close_12m = past_12m['close'].mean()
                    if avg_amt_12m > 0 and avg_close_12m > 0:
                        monthly_data.loc[idx, 'turnover_12m'] = avg_vol_12m / (avg_amt_12m / avg_close_12m)
                
                # 10. 对数市值
                if 'market_cap' in monthly_data.columns and pd.notna(row.get('market_cap')) and row['market_cap'] > 0:
                    monthly_data.loc[idx, 'log_market_cap'] = np.log(row['market_cap'])
        
        # 统一计算标准定义的 momentum 指标（使用月末价格）
        monthly_data = monthly_data.sort_values(['code', 'month'])
        monthly_data['mom_3m'] = monthly_data.groupby('code')['close'].pct_change(3)
        monthly_data['mom_6m'] = monthly_data.groupby('code')['close'].pct_change(6)
        monthly_data['mom_12m'] = monthly_data.groupby('code')['close'].pct_change(12)
        
        # 统一计算正确的月度收益率（标签）：按股票排序后用 groupby pct_change
        monthly_data['ret_m1'] = monthly_data.groupby('code')['close'].pct_change()
        
        return monthly_data

    def preprocess_panel(self, panel):
        """
        对面板数据进行预处理：缺失值填充、异常值处理、标准化
        """
        df = panel.copy()
        label_col = 'ret_m1'
        feature_cols = [c for c in df.columns if c not in ['month', 'code', 'date', label_col]]
        
        # 强制数值转换 + float32，避免 object dtype
        for col in feature_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype(np.float32)
        
        # 前向填充
        df = df.sort_values(['code', 'month'])
        df[feature_cols] = df.groupby('code')[feature_cols].ffill()
        
        # 用当月截面中位数填充
        for col in feature_cols:
            median_by_month = df.groupby('month')[col].transform('median')
            df[col] = df[col].fillna(median_by_month)
        
        # 剩余 NaN 填 0
        df[feature_cols] = df[feature_cols].fillna(0.0)
        
        # 异常值截断（5倍标准差）
        for col in feature_cols:
            col_mean = df[col].mean()
            col_std = df[col].std()
            if col_std and not pd.isna(col_std):
                df[col] = df[col].clip(
                    col_mean - self.outlier_clip * col_std,
                    col_mean + self.outlier_clip * col_std
                )
        
        # z-score 标准化（仅对特征，不对标签）
        if self.normalize_method == 'zscore':
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with np.errstate(invalid='ignore'):
                    for col in feature_cols:
                        mean_by_month = df.groupby('month')[col].transform('mean')
                        std_by_month = df.groupby('month')[col].transform('std')
                        std_by_month = std_by_month.replace(0, np.nan)
                        df[col] = (df[col] - mean_by_month) / (std_by_month + 1e-8)
                        df[col] = df[col].fillna(0.0).astype(np.float32)
        
        # 标签列：只填充缺失值，不做标准化
        if label_col in df.columns:
            df[label_col] = pd.to_numeric(df[label_col], errors='coerce').astype(np.float32)
            df[label_col] = df.groupby('code')[label_col].ffill()
            df[label_col] = df[label_col].fillna(0.0)
        
        return df

    def build_sequences(self, panel, target_months):
        """
        构建序列数据：为每个目标月份生成 (num_stocks, seq_len, num_features) 的序列
        返回字典格式，兼容 train.py 的索引方式
        """
        panel = panel.sort_values(['code', 'month'])
        # 只使用预定义的特征列，排除原始列和标签列
        feature_cols = [c for c in self.feature_names if c in panel.columns]
        missing = [c for c in self.feature_names if c not in panel.columns]
        if missing:
            logger.warning(f"缺失特征: {missing}")
        logger.info(f"实际特征数: {len(feature_cols)}，特征列: {feature_cols}")

        sequences = {}
        labels = {}
        codes_dict = {}

        for i, month in enumerate(target_months):
            if i % 10 == 0:
                logger.info(f"构建序列进度: {i}/{len(target_months)} months...")

            month_data = panel[panel['month'] == month]
            available_codes = month_data['code'].unique()

            month_seqs = []
            month_labels = []
            month_codes = []

            for code in available_codes:
                history = panel[(panel['code'] == code) & (panel['month'] < month)]
                history = history.sort_values('month').tail(self.sequence_length)

                if len(history) < self.sequence_length:
                    continue

                # 提取特征序列
                seq = history[feature_cols].values.astype(np.float32)
                month_seqs.append(seq)

                # 当月标签（ret_m1）
                label_row = month_data[month_data['code'] == code]
                if len(label_row) > 0 and 'ret_m1' in label_row.columns:
                    month_labels.append(label_row['ret_m1'].values[0])
                else:
                    month_labels.append(0.0)

                month_codes.append(code)

            if month_seqs:
                sequences[month] = np.array(month_seqs, dtype=np.float32)
                labels[month] = np.array(month_labels, dtype=np.float32)
                codes_dict[month] = month_codes

        total = sum(len(v) for v in sequences.values())
        logger.info(f"构建序列完成: {total} 条样本，覆盖 {len(sequences)} 个月")
        return sequences, labels, target_months, codes_dict


class DataSplit:
    """数据划分：训练/验证/测试集"""
    
    @staticmethod
    def temporal_split(panel, train_end, val_end):
        """
        按时间划分数据集
        
        Args:
            panel: DataFrame with 'month' column
            train_end: 训练集结束月份 (Period)
            val_end: 验证集结束月份 (Period)
        """
        train = panel[panel['month'] <= train_end]
        val = panel[(panel['month'] > train_end) & (panel['month'] <= val_end)]
        test = panel[panel['month'] > val_end]
        return train, val, test
    
    @staticmethod
    def get_target_months(panel, start_month=None, end_month=None):
        """获取目标月份列表（用于序列构建）"""
        months = sorted(panel['month'].unique())
        if start_month:
            months = [m for m in months if m >= start_month]
        if end_month:
            months = [m for m in months if m <= end_month]
        return months


if __name__ == '__main__':
    # 简单测试
    logging.basicConfig(level=logging.INFO)
    
    # 创建测试数据
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    codes = ['000001.SZ', '000002.SZ']
    
    daily_frames = []
    for code in codes:
        df = pd.DataFrame({
            'date': dates,
            'open': np.random.randn(len(dates)).cumsum() + 10,
            'high': np.random.randn(len(dates)).cumsum() + 11,
            'low': np.random.randn(len(dates)).cumsum() + 9,
            'close': np.random.randn(len(dates)).cumsum() + 10,
            'volume': np.random.randint(1000000, 10000000, len(dates)),
            'amount': np.random.randint(10000000, 100000000, len(dates)),
        })
        df['code'] = code
        df['close'] = df['close'].clip(1, None)
        daily_frames.append(df)
    
    df_daily = pd.concat(daily_frames, ignore_index=True)
    df_daily['month'] = df_daily['date'].dt.to_period('M')
    df_monthly = df_daily.sort_values(['code', 'date']).groupby(['code', 'month']).tail(1).copy()
    
    engineer = FeatureEngineer()
    panel = engineer.compute_features(df_daily, df_monthly)
    print("面板数据形状:", panel.shape)
    print("特征列:", [c for c in panel.columns if c not in ['month', 'code', 'date']])
    
    processed = engineer.preprocess_panel(panel)
    print("预处理后缺失值:", processed.isnull().sum().sum())
