import sys, logging, importlib.util
from pathlib import Path
import pandas as pd
import numpy as np
import torch

PROJECT_ROOT = Path('E:/data-ext/all_shiyan/alphaportfolio_a_share').resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 直接加载 backtest.py 避免与 backtest/ 包冲突
bt_path = PROJECT_ROOT / 'backtest.py'
spec = importlib.util.spec_from_file_location("backtest_script", str(bt_path))
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)
prepare_test_data = bt.prepare_test_data
build_model = bt.build_model
load_model = bt.load_model

from backtest.engine import BacktestEngine, BenchmarkEngine
from backtest.metrics import print_metrics_table
from utils.config import ModelConfig

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

print("=" * 70)
print("Backtest with Historical CSI300 Constituents (No Plot)")
print("=" * 70)

# 1. Data preparation
logger.info("Step 1: Preparing test data...")
test_data, returns_panel = prepare_test_data()
if test_data is None:
    logger.error("Data preparation failed!")
    sys.exit(1)

logger.info(f"Data ready: {len(test_data['features'])} months, {len(test_data['returns'])} returns")

# 2. Build model
sample_month = next(iter(test_data['features']))
feature_dim = test_data['features'][sample_month].shape[-1]
cfg = ModelConfig(feature_dim=feature_dim)
model = build_model(cfg, feature_dim=feature_dim).to('cpu')

# 3. Load checkpoint
cp = Path('./results/checkpoints/best_model.pt')
if not load_model(cp, model, 'cpu'):
    logger.error("Failed to load checkpoint")
    sys.exit(1)

# 4. Run backtest
logger.info("Step 4: Running backtest...")
engine = BacktestEngine(transaction_cost=0.0015, risk_free_rate=0.025)
result = engine.run(
    model,
    test_data['features'],
    test_data['returns'],
    test_data['months'],
    test_data.get('codes_dict'),
    'cpu'
)

# 5. Benchmark
benchmark = BenchmarkEngine(transaction_cost=0.0015)
eq_result = benchmark.equal_weight(returns_panel, test_data['months'])

# 6. Print results
logger.info("\n" + "=" * 70)
logger.info("Backtest Results (Historical Constituents, Survivorship Bias Fixed)")
logger.info("=" * 70)

results = {'AlphaPortfolio': result, 'Equal Weight': eq_result}
print_metrics_table(results)

logger.info("\n" + "=" * 70)
logger.info("Key Metrics:")
logger.info(f"  AlphaPortfolio Annual Return:  {result.annual_return:.2%}")
logger.info(f"  AlphaPortfolio Sharpe:         {result.sharpe_ratio:.4f}")
logger.info(f"  AlphaPortfolio Max Drawdown:   {result.max_drawdown:.2%}")
logger.info(f"  AlphaPortfolio Avg Turnover:   {result.avg_turnover:.4f}")
logger.info(f"  Equal Weight Annual Return:    {eq_result.annual_return:.2%}")
logger.info(f"  Equal Weight Sharpe:           {eq_result.sharpe_ratio:.4f}")
logger.info("=" * 70)

# 7. Save results to text file
report_path = Path('./results/reports/backtest_results_hist.txt')
report_path.parent.mkdir(parents=True, exist_ok=True)
with open(report_path, 'w') as f:
    f.write("Backtest Results (Historical CSI300 Constituents)\n")
    f.write("=" * 70 + "\n")
    f.write(f"AlphaPortfolio Annual Return:  {result.annual_return:.2%}\n")
    f.write(f"AlphaPortfolio Sharpe:         {result.sharpe_ratio:.4f}\n")
    f.write(f"AlphaPortfolio Max Drawdown:   {result.max_drawdown:.2%}\n")
    f.write(f"AlphaPortfolio Avg Turnover:   {result.avg_turnover:.4f}\n")
    f.write(f"Equal Weight Annual Return:    {eq_result.annual_return:.2%}\n")
    f.write(f"Equal Weight Sharpe:           {eq_result.sharpe_ratio:.4f}\n")
    f.write("=" * 70 + "\n")

logger.info(f"Results saved to: {report_path}")
print("\nDone!")
