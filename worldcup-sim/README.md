# World Cup Monte Carlo Simulator

基于 Elo 评分、双泊松进球模型和蒙特卡洛模拟的 2026 世界杯夺冠概率预测系统。

## 架构说明

三个核心组件各司其职:

1. **Elo 引擎** (`src/elo.py`): 量化球队实力
   - 动态评分系统，源自国际象棋
   - 使用历史比赛结果更新球队评分
   - 考虑主场优势、净胜球、比赛权重

2. **双泊松模型** (`src/goal_model.py`): 强弱差距→具体比分
   - 用 Poisson 回归将 Elo 差映射到期望进球数 (λ)
   - 计算任意比分的概率分布
   - 输出胜平负、大小球概率

3. **蒙特卡洛模拟器** (`src/simulate.py`): 单场→整届赛事
   - 按 2026 赛制 (48 队、12 组、32 强淘汰) 暴力推演
   - 重复模拟 10 万 + 次得到概率分布
   - 输出夺冠、进四强、小组出线等概率

## 快速开始

```bash
cd worldcup-sim

# 运行 1000 次模拟
python src/simulate.py --n-sims 1000

# 运行 10 万次模拟 (更准确)
python src/simulate.py --n-sims 100000 --quiet

# 查看单个组件测试
python src/elo.py          # Elo 引擎测试
python src/goal_model.py   # 进球模型测试
python src/match.py        # 单场模拟器测试
python src/tournament.py   # 完整一届赛事演示
```

## 项目结构

```
worldcup-sim/
├── data/
│   ├── raw/results.csv          # 历史比赛数据 (待下载)
│   └── teams_2026.yaml          # 48 队名单及分组 (待完善)
├── src/
│   ├── elo.py                   # Elo 评分引擎 [M1✓]
│   ├── goal_model.py            # 泊松回归模型 [M2✓]
│   ├── match.py                 # 单场模拟器 [M3✓]
│   ├── tournament.py            # 2026 赛制引擎 [M4✓]
│   ├── simulate.py              # MC 主循环 [M5✓]
│   └── calibrate.py             # 回测校准 (TODO)
├── notebooks/
│   └── exploration.ipynb        # 数据分析笔记
├── outputs/                     # 模拟结果 CSV
└── README.md
```

## 里程碑进度

- [x] **M1 — Elo 引擎**: 读取历史 CSV,逐场更新评分
- [x] **M2 — 进球模型**: Poisson 回归拟合 elo_diff → λ
- [x] **M3 — 单场模拟器**: 批量抽比分，处理淘汰赛平局
- [x] **M4 — 赛制引擎**: 小组排名、8 个最佳第三、对阵树
- [x] **M5 — MC 主循环**: 跑 N 次模拟，输出概率表
- [ ] **M6 — 回测校准**: 用 2018/2022 数据验证模型

## 依赖

```bash
pip install pandas numpy statsmodels matplotlib pyyaml pytest
```

## 使用示例

### 1. 单场比赛预测

```python
from goal_model import GoalModel
from match import MatchSimulator

model = GoalModel()
model.set_coefficients(beta0=0.35, beta1=0.003, beta_home=0.25)

sim = MatchSimulator(model)
probs = model.match_probabilities(elo_home=2085, elo_away=1750, is_neutral=True)

print(f"阿根廷胜：{probs['home_win']:.1%}")
print(f"平局：{probs['draw']:.1%}")
print(f"加拿大胜：{probs['away_win']:.1%}")
print(f"大 2.5 球：{probs['over_2_5']:.1%}")
```

### 2. 整届赛事模拟

```python
from simulate import MonteCarloSimulator
from tournament import load_default_teams

sim = MonteCarloSimulator()
teams_config = load_default_teams()
sim.setup_tournament(teams_config)

results = sim.run_simulations(n_sims=10000)
print(results[['team', 'champion_prob', 'semi_final_prob']].head(10))
```

## 下一步改进

1. **数据接入**: 下载 martj42/international_results 的 4 万场历史数据
2. **模型校准**: 用 2018/2022 世界杯回测，调整泊松回归系数
3. **Dixon-Coles 修正**: 改进低比分 (0-0, 1-1) 概率估计
4. **特征工程**: 加入主办国加成、海拔、旅途距离等因素
5. **赔率对比**: 对接 Pinnacle 收盘赔率，寻找价值投注机会

## 参考资料

- [World Football Elo Ratings](https://www.eloratings.net/)
- [Dixon & Coles (1997): Modeling Association Football Scores](https://www.jstor.org/stable/2986117)
- [martj42/international_results](https://github.com/martj42/international_results)
- FIFA 2026 World Cup Format 官方文件
