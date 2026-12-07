# CS2 开局路线 · Mirage

PGL 新加坡 Major 2026 第三阶段加入了俯视镜头和选手路线描线。这个独立演示在二维地图上重现逐步描线，并叠加一份开局生成的走位推演。[PGL 转播技术预告](https://x.com/pglesports/status/2128006344867479562)

## 打开演示

[在线演示](https://coralr-1.github.io/cs2-opening-routes/) · 下载仓库后也可以双击 `index.html` 离线打开。

- **真实描线**随时间播放选手实际跑过的轨迹。
- **开局预测**在 +0 秒显示未来 8 秒的一条候选路线。
- **叠图对照**把预测虚线叠在逐渐出现的真实实线上。点击选手名字可聚焦路线。

## 样本和方法

两轮数据来自 2026 年 12 月 2 日 Falcons 对 100 Thieves 的 Mirage 手枪局。冻结时间结束定为 0 秒，轨迹按每秒一个点采样，网页在点之间作线性插值。蓝色代表 CT，橙色代表 T，底图是可走格子示意。[Subtick 比赛回放](https://subtick.gg/pro/matches/falcons-vs-100-thieves-pgl-major-singapore-2026-2026-12-02/mirage) · [HLTV 比赛页](https://www.hltv.org/matches/2400756/falcons-vs-100-thieves-pgl-major-singapore-2026)

预测由本地 CS2 走位模型推理生成。输入包括冻结结束时的位置和朝向、地图、选手、战队、攻防和比分，装备额用历史手枪局中位数代入。真实后续事件仅用于对照。原模型以回合事件为条件训练，本次将全部事件条件屏蔽后运行。网页读取两轮预计算的输出，仓库公开的是可视化实现和样例轨迹。

| 回合 | 1–8 秒平均位置误差 | 8 秒时位置误差 |
| --- | ---: | ---: |
| 1 | 252.9 | 556.6 |
| 13 | 497.2 | 1046.5 |

误差是十名选手的二维位置直线距离，单位为游戏坐标单位。这是小样本演示。

## 重新推理

`reproduction/opening_routes.py` 记录了回放坐标提取、事件条件屏蔽、模型推理和评估流程。重新推理依赖创作者本地 CS2 项目的 `p10_motion`、模型权重和历史手枪局数据。具备这些文件后，可用本地项目的 Python 环境运行 `python reproduction/opening_routes.py --refresh-demo` 并生成两轮对照结果。
