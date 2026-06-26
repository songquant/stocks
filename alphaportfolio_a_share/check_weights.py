import sys, torch, numpy as np, importlib.util
from pathlib import Path

bt_path = Path('E:/data-ext/all_shiyan/alphaportfolio_a_share/backtest.py')
spec = importlib.util.spec_from_file_location("backtest_script", str(bt_path))
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)
prepare_test_data = bt.prepare_test_data
build_model = bt.build_model
ModelConfig = bt.ModelConfig

device = 'cpu'
print("=" * 60)
print("模型权重诊断")
print("=" * 60)

print("\n1. 准备测试数据...")
test_data, _ = prepare_test_data()
if test_data is None:
    print("数据准备失败！")
    sys.exit(1)

valid_months = [m for m in test_data['months'] if m in test_data['features']]
print(f"   有效月份: {len(valid_months)} 个")

print("\n2. 构建模型...")
sample = next(iter(test_data['features']))
cfg = ModelConfig(feature_dim=test_data['features'][sample].shape[-1])
model = build_model(cfg, feature_dim=cfg.feature_dim).to(device)

cp = Path('./results/checkpoints/best_model.pt')
checkpoint = torch.load(cp, map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"   checkpoint: {cp}")

model.eval()
print("\n3. 逐月检查权重分布...")
issues = []
for month in valid_months[:12]:
    with torch.no_grad():
        feat = test_data['features'][month].unsqueeze(0).to(device)
        weights, scores = model(feat)
        w = weights[0].cpu().numpy()
        total = np.sum(w)
        max_w = np.max(w)
        pos_count = np.sum(w > 1e-6)
        neg_count = np.sum(w < -1e-6)
        status = "OK" if abs(total - 1.0) < 0.01 else "WARNING"
        if status != "OK":
            issues.append(f"  {month}: sum={total:.6f}")
        print(f"  {month}: sum={total:.6f}, max={max_w:.6f}, pos={pos_count}, neg={neg_count} [{status}]")

if valid_months:
    with torch.no_grad():
        w = model(test_data['features'][valid_months[0]].unsqueeze(0).to(device))[0][0].cpu().numpy()
        print(f"\n4. 首月 Top10 权重: {np.sort(w)[-10:]}")

print("\n" + "=" * 60)
if issues:
    print(f"发现 {len(issues)} 个月份权重未归一化")
    for i in issues: print(i)
else:
    print("权重已归一化（sum≈1.0）。187% 收益可能来自：")
    print("  1. 幸存者偏差（CSI300 成分股用当前列表而非历史列表）")
    print("  2. 特征计算引入了未来信息（look-ahead bias）")
    print("  3. 训练/测试数据划分不当（训练数据泄露到测试期）")
print("=" * 60)
