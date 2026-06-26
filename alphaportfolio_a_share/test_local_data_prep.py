import sys, logging, importlib.util
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path('E:/data-ext/all_shiyan/alphaportfolio_a_share').resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

bt_path = PROJECT_ROOT / 'backtest.py'
spec = importlib.util.spec_from_file_location("backtest_script", str(bt_path))
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

print("=" * 70)
print("Local Data Preparation Test (Historical CSI300 Constituents)")
print("=" * 70)

print("\nRunning prepare_test_data...")
test_data, returns_panel = bt.prepare_test_data()

if test_data is None:
    print("\nFAILED: Data preparation returned None")
    sys.exit(1)

print(f"\n{'='*70}")
print("SUCCESS: Data preparation completed")
print(f"{'='*70}")

print(f"\nFeatures: {len(test_data['features'])} months")
print(f"Returns: {len(test_data['returns'])} months")
print(f"Codes dict: {len(test_data.get('codes_dict', {}))} months")

# Monthly stock counts
print(f"\nMonthly stock count (from codes_dict):")
for i, month in enumerate(sorted(test_data['codes_dict'].keys())[:5]):
    print(f"  {month}: {len(test_data['codes_dict'][month])} stocks")

for i, month in enumerate(sorted(test_data['codes_dict'].keys())[-5:]):
    print(f"  {month}: {len(test_data['codes_dict'][month])} stocks")

# Returns panel stats
print(f"\nReturns panel: {len(returns_panel)} rows")
month_counts = returns_panel.groupby('month').size()
print(f"  Monthly stock count (from returns_panel):")
print(f"  Min: {month_counts.min()} at {month_counts.idxmin()}")
print(f"  Max: {month_counts.max()} at {month_counts.idxmax()}")
print(f"  Mean: {month_counts.mean():.1f}")
print(f"  First 3 months: {month_counts.head(3).to_dict()}")
print(f"  Last 3 months: {month_counts.tail(3).to_dict()}")

# Check feature dimensions consistency
print(f"\nFeature dimensions:")
feature_shapes = {}
for month in sorted(test_data['features'].keys())[:5]:
    feat = test_data['features'][month]
    shape = tuple(feat.shape)
    feature_shapes[shape] = feature_shapes.get(shape, 0) + 1
    print(f"  {month}: {shape}")

print(f"\nAll feature shapes seen: {list(feature_shapes.keys())}")
print(f"\n{'='*70}")
print("Data preparation is READY for backtesting.")
print(f"{'='*70}")
print("\nNEXT STEPS:")
print("1. Copy checkpoint from server to local:")
print("   scp root@htdata01:/run/media/root/Data/stocks/alphaportfolio_a_share/results/checkpoints/best_model.pt")
print("     E:/data-ext/all_shiyan/alphaportfolio_a_share/results/checkpoints/")
print("2. Or train locally: python train.py")
print("3. Then run backtest: python backtest.py")
