# CS2 全地图开局路线预测

[地图演示](https://coralr-1.github.io/cs2-opening-routes/) · [测试报告与文件校验](evaluation.json) · [历史数据版本](https://github.com/weyoung-open-lab/cs2-s-tier-demos/releases/tag/clean-v1)

覆盖历史库里的 **Ancient、Anubis、Cache、Dust II、Inferno、Mirage、Nuke、Overpass、Train 和 Vertigo**。每张图有独立的路线模型和保留测试集，网页展示对应测试集里的一场样本。数据来自 `clean-v1` 历史职业比赛 Demo。

## 地图和操作

- 从右上角选地图。全图和跟拍都使用 Valve 的雷达贴图及游戏世界坐标。
- **开局预测**从冻结结束时的位置推演未来 10 秒。**上回合**显示开局时已经结束的比赛记录。点 **实战对照** 才加载该样本本回合的真实轨迹，实线随着时间显示。
- Nuke、Train 和 Vertigo 可以切换上下层雷达。历史轨迹模型使用 XY 坐标，上下层共用平面投影。
- 雷达图链接到固定版本的公开 Valve 资源提取镜像。历史比赛版本和可用雷达的版本可能有地图细节差异。暗底网格是贴图加载失败时的备用图。[主雷达镜像](https://github.com/MurkyYT/cs2-map-icons) · [Train 与 Vertigo 雷达镜像](https://github.com/2mlml/cs2-radar-images)

## 数据时间线

1. **数据版本固定。** `clean-v1` 发布于 2026 年 11 月 24 日 04:53 UTC。训练前核对源表与轨迹文件的 SHA-256。完整回合前序比分以已有胜负重算；有缺失或比分推补的地图排除。
2. **按赛事先后切分。** 每张图分别用早期赛事拟合路线原型和模型，用后续赛事选权重，再用更晚的比赛测试。三组的比赛 ID 互斥。常见地图以 E63 为验证，E64–E65 为测试。Overpass、Train 和 Vertigo 按各自最后出现的历史赛事设置切分。
3. **预测只读开局文件。** 当前输入包括十名选手的出生位置、面向、身份、攻防、装备值、护甲、头盔与已完成回合比分。上回合输入只来自同一张图已经结束的相邻回合，包括早期走位、胜负、下包、击杀与存活。用于展示的队名独立读取。
4. **先锁定预测，再评分。** 开局输入、模型与模板、预测和真值分别存放。推理只打开权重、模板和开局文件，并写下预测哈希；评分验证哈希后才读取真实路线。测试轨迹不参与路线库、权重选择和训练。
5. **同一个模型对比两组输入。** 测试时对同一冻结快照分别保留或屏蔽上回合条件。误差按仍存活选手的 1–10 秒二维位置距离计算，单位为游戏坐标单位。

每张图的事件、比赛名单、训练/验证样本数、测试误差和预测哈希见 [evaluation.json](evaluation.json)。网页的候选权重用于排列路线。

## 复现

使用 Python 环境中的 NumPy、pandas、PyArrow、PyTorch 和 scikit-learn。本地路径 `~/cs2sim/data/clean` 放置已校验的 `clean-v1` 资源。

```bash
MODEL_DIR=./historical-models
python reproduction/context_routes.py --artifacts "$MODEL_DIR" --stage fit
python reproduction/context_routes.py --artifacts "$MODEL_DIR" --stage prepare
python reproduction/context_routes.py --artifacts "$MODEL_DIR" --stage forecast
python reproduction/context_routes.py --artifacts "$MODEL_DIR" --stage score
python reproduction/export_site.py --artifacts "$MODEL_DIR"
```

加 `--map de_mirage` 可对单张地图运行训练、准备、推理或评分。网页导出需要十张图的产物。
