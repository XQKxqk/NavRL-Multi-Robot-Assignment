# NavRL 风格 · 六机器人协同避障（2D 仿真演示）

一组纯 Python（NumPy + Matplotlib）的二维多机器人避障仿真，用来快速产出课堂/作业所需的演示视频。
三种场景共用同一套控制器，差别只在障碍配置（静态 / 动态 / 混合）。

- 场地 36 × 36 m，6 台机器人（实心圆点），目标位置用同色星标表示
- 每台机器人 72 束虚拟激光雷达感知，按“净空 + 危险度 + 目标朝向 + 转向代价”选择航向
- 机器人之间互为动态障碍，并额外设置 0.45 m 安全余量
- **不进入其他机器人的终点**：他人终点按禁入圆（0.55 m）处理
- **六台同时到达**：两段式协同（各自驶到终点前 1.55 m 的集结点 → 全部就位 → 统一起跑冲刺）

## 三个版本

| # | 脚本 | 场景 | 障碍 | 视频 |
|---|------|------|------|------|
| 1 | `src/navrl_style_6robots.py` | 15 个静态障碍 | 灰色，半径 0.39–0.75 m | `media/navrl_style_6robots.mp4` |
| 2 | `src/navrl_dynamic_6robots.py` | 15 个动态障碍 | 橙色，漂移速度 ×2 | `media/navrl_dynamic_6robots.mp4` |
| 3 | `src/navrl_mixed_6robots.py` | 7 动态 + 8 静态 | 橙色漂移 + 灰色固定 | `media/navrl_mixed_6robots.mp4` |

三版实测指标（终端直接打印，可复现）：

| 版本 | 分辨率/帧率 | 时长 | 到达时间差 | 机器人互撞 | 撞障碍 | 离障碍最近 | 侵入他人终点 |
|------|-------------|------|-----------|-----------|--------|-----------|--------------|
| 1 静态 | 720×720 / 30 fps | 15.9 s | 0.00 s | 0 | 0 | 0.46 m | 0 |
| 2 动态 | 720×720 / 30 fps | 15.8 s | 0.00 s | 0 | 0 | 0.09 m | 0 |
| 3 混合 | 720×720 / 30 fps | 16.7 s | 0.00 s | 0 | 0 | 0.11 m | 0 |

> 修订说明：动态障碍的漂移速度整体提升到 5 倍（`SPEED_UP = 5.0`，幅度不变，峰值 0.80–1.27 m/s）；六台机器人改为统一巡航速度（1.90 / 2.50 / 2.90 m/s），彼此速度相近，路径长度差由集结点等待吸收。

## 预览

![静态障碍版](media/preview_01_static_obstacles.png)
![动态障碍版](media/preview_02_dynamic_obstacles.png)
![混合障碍版](media/preview_03_mixed_obstacles.png)

视频：`media/*.mp4`（GitHub 网页可直接在线播放）。

## 快速开始

```bash
# 依赖（Ubuntu 22.04 已验证）
sudo apt update
sudo apt install -y python3-numpy python3-matplotlib ffmpeg
# 需要弹窗实时查看时再装：sudo apt install -y python3-tk

cd src
python3 navrl_style_6robots.py            # 生成 navrl_style_6robots.mp4
python3 navrl_dynamic_6robots.py --gif    # 生成 gif（需要 pillow）
python3 navrl_mixed_6robots.py --show     # 实时窗口
```

Windows / macOS 也可以，`pip install numpy matplotlib imageio-ffmpeg` 即可；若 ffmpeg 不在 PATH，
在脚本里加上 `matplotlib.rcParams["animation.ffmpeg_path"] = "<你的 ffmpeg 路径>"`。

运行结束会在终端打印：步数、机器人互撞次数、撞障碍次数、最小离障碍距离、
侵入他人终点次数、每台到达时刻与最大到达时间差。

## 目录结构

```
navrl-2d-sim/
├── README.md
├── src/
│   ├── navrl_style_6robots.py     # 静态障碍版
│   ├── navrl_dynamic_6robots.py   # 动态障碍版
│   └── navrl_mixed_6robots.py     # 混合障碍版
└── media/
    ├── navrl_style_6robots.mp4
    ├── navrl_dynamic_6robots.mp4
    ├── navrl_mixed_6robots.mp4
    └── preview_*.png
```

## 算法要点

1. **感知**：从机体位置向四周发 72 条射线，与所有圆（障碍 + 其他机器人 + 他人终点）以及场地边界求交，得到距离图。
2. **决策**：在 ±80° 内以 5° 为步长枚举候选航向，代价函数为

   ```
   cost = 10·max(0, 1.80 − clearance)     # 前向净空不足
        + 70·hazard                       # 危险度（净空进入安全边界时急剧增大）
        + 3.5·max(0, 1.3 − side)          # 侧向过窄
        + 1.5·|heading − goal_dir|        # 偏离目标方向
        + 0.8·|Δheading|                  # 转向代价
        + 6·Σ(其他机器人靠近且方向对齐)
   ```

   取代价最小的航向，用 `ω = Δθ / dt` 限幅到 3.0 rad/s。
3. **统一速度**：所有机器人的名义速度都是同一个 `V_CRUISE`，只在净空不足时按同一规则临时减速，因此六台快慢一致。
4. **协同到达**：先各自导航到终点前 `STAGE_DIST` 的集结点（集结点会自动选一个避开障碍与他人终点的方位），
   全部就位后以同一速度冲向各自星标，路径长度差由等待吸收，因此结束帧同时变 `6/6`。
5. **终端收敛**：距目标 0.8 m 内切换为纯追踪，速度按 `2.2 × 剩余距离` 收敛，避免高速绕圈。
6. **动态障碍**：`amp·(1−cos(ω·SPEED_UP·t))`，`SPEED_UP = 5.0` 表示比模板漂移快 5 倍，`t = 0` 时与模板首帧一致。

## 常用参数

| 参数 | 含义 | 默认值 |
|------|------|--------|
| `ROBOT_R` | 机器人半径 | 0.36 m |
| `V_CRUISE` | 六台统一巡航速度 | 1.90 / 2.50 / 2.90 m/s |
| `V_MAX` | 速度上限 | 3.20 m/s |
| `W_MAX` | 角速度上限 | 3.0 rad/s |
| `SPEED_UP` | 动态障碍速度倍率 | 5.0 |
| `GOAL_R` | 他人终点禁入半径 | 0.55 m |
| `SAFE_MARGIN` | 机器人间额外余量 | 0.45 m |
| `STAGE_DIST` | 集结点到终点距离 | 1.55 m |
| `N_RAYS` / `MAX_RANGE` | 激光束数 / 量程 | 72 / 4.5 m |
| `DT` | 控制周期 | 0.1 s |

换一批路径只需改 `ROBOTS` 里的 `start` 与 `goal`，集结点会自动重算；
动态障碍想更快就调大 `SPEED_UP`，想漂得更远就调大 `DYNAMIC` 里各条的 `amp`。

## 说明

- 场景布局、配色、图例与标题格式参照课程提供的 NavRL 风格模板视频复刻，本仓库只重做了机器人的路径与协同逻辑。
- 动画按控制步线性插值到 30 fps，因此播放时长与画面上的 `Time` 一致。
- 输出视频约 150–220 KB，可直接用 Git 管理，无需 Git LFS。