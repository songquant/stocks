import sys, logging
from pathlib import Path
import importlib.util

# 加载 fetch_baostock
fetcher_path = Path('E:/data-ext/all_shiyan/alphaportfolio_a_share/data/fetch_baostock.py')
spec = importlib.util.spec_from_file_location("fetch_baostock", str(fetcher_path))
fetcher_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetcher_mod)
BaoStockDataFetcher = fetcher_mod.BaoStockDataFetcher

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

print("=" * 60)
print("历史成分股 vs 当前成分股 对比测试")
print("=" * 60)

fetcher = BaoStockDataFetcher(data_dir='./data/raw')

# 1. 获取当前成分股
print("\n1. 获取当前 CSI300 成分股...")
current = fetcher.get_csi300_constituents()
current_codes = set(current['code'])
print(f"   当前成分股: {len(current_codes)} 只")

# 2. 获取历史成分股（2019-2024，半年查询）
print("\n2. 获取历史 CSI300 成分股（2019-2024）...")
historical = fetcher.get_historical_csi300_constituents("2019-01-01", "2024-12-31")
if historical.empty:
    print("   历史成分股获取失败！")
    sys.exit(1)

print(f"   历史记录: {len(historical)} 行, {len(historical['month'].unique())} 个月")

# 3. 统计差异
print("\n3. 统计差异...")
all_historical_codes = set(historical['code'])
print(f"   历史涉及的所有股票: {len(all_historical_codes)} 只")

only_in_current = current_codes - all_historical_codes
only_in_historical = all_historical_codes - current_codes
print(f"   仅在当前列表中的: {len(only_in_current)} 只")
if only_in_current:
    print(f"     示例: {sorted(list(only_in_current))[:5]}")
print(f"   仅在历史列表中的: {len(only_in_historical)} 只")
if only_in_historical:
    print(f"     示例: {sorted(list(only_in_historical))[:5]}")

# 4. 逐月统计股票数量
month_counts = historical.groupby('month').size()
print(f"\n4. 逐月股票数量:")
print(f"   平均: {month_counts.mean():.1f}")
print(f"   最小: {month_counts.min()} (月份: {month_counts.idxmin()})")
print(f"   最大: {month_counts.max()} (月份: {month_counts.idxmax()})")
print(f"   首月: {month_counts.index[0]} -> {month_counts.iloc[0]} 只")
print(f"   末月: {month_counts.index[-1]} -> {month_counts.iloc[-1]} 只")

# 5. 幸存者偏差影响估算
print("\n5. 幸存者偏差影响估算:")
print(f"   如果回测只使用当前 {len(current_codes)} 只成分股...")
print(f"   实际历史上涉及 {len(all_historical_codes)} 只不同的股票")
print(f"   有 {len(only_in_historical)} 只历史成分股被排除（可能包含表现较差者）")
print(f"   这会导致策略只看到'幸存者'，产生虚假超额收益")

print("\n" + "=" * 60)
print("结论: 历史成分股查询成功，幸存者偏差确认存在！")
print("=" * 60)
