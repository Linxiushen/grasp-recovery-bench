# Resume-ready project copy

Use "simulation" or "仿真" wherever the project is shortened. Numbers and definitions come from the [frozen evaluation](../RESULTS.md); none are physical-robot claims.

## 中文

**项目名：** Grasp Recovery Bench｜仿真抓取失败恢复评测

- 构建 Meta-World Sawyer 闭环抓取失败恢复基准，在 50 个未见种子、6 种条件下评估 4 个冻结策略，共完成 1,200 回合；分别记录故障是否实际发生、新抓取及目标到达。
- 设计同架构、同 5,103 帧预算的视觉行为克隆对照；加入恢复示教后，普通抓空的严格恢复由 0/50 升至 21/50，普通掉落由 0/50 升至 34/50，无故障目标成功率由 45/50 变为 48/50。
- 增加固定时刻抓空与 4 像素相机偏移压力测试；后者使显式视觉控制器的无故障目标成功率从 20/20 降至 1/20，定位了相机配准这一迁移风险。

## English

**Project:** Grasp Recovery Bench | Simulation-only robot recovery evaluation

- Built a closed-loop grasp-recovery benchmark in Meta-World Sawyer, evaluating four frozen policies across six conditions and 50 unseen seeds (1,200 episodes), with separate records for observed faults, new grasps, and goal arrival.
- Compared visual BC policies with identical architecture and 5,103-frame budgets; recovery demonstrations raised strict recovery from 0/50 to 21/50 after ordinary misses and from 0/50 to 34/50 after ordinary drops, while clean-task goal success changed from 45/50 to 48/50.
- Added a fixed-step miss control and a four-pixel camera-shift stress test; the latter reduced the explicit visual controller's clean-task goal success from 20/20 to 1/20, revealing camera registration as a transfer risk.
