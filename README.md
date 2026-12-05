# NavRL 风格 · 六机器人协同避障仿真（2D）

纯 Python（NumPy + Matplotlib）实现的多机器人避障演示：36 × 36 m 场地、6 台机器人、三种障碍场景。
共用同一套控制器，**六台同时到达、互不碰撞、不进入他人终点**。

## 演示视频

三段视频内嵌在本页，可直接播放。成片规格：720 × 720，30 fps，16–17 s，150–250 KB。

### ① 15 个静态障碍 · 15.9 s

源码：`navrl-2d-sim/src/navrl_style_6robots.py`

<!-- 视频①粘贴处：把拖入 mp4 生成的 user-attachments 链接单独占一行放在下方 -->



https://github.com/user-attachments/assets/e77541ea-4d5b-4cd7-a6e0-d10ac3365ee8


### ② 15 个动态障碍 · 15.8 s

源码：`navrl-2d-sim/src/navrl_dynamic_6robots.py`

<!-- 视频②粘贴处：把拖入 mp4 生成的 user-attachments 链接单独占一行放在下方 -->



https://github.com/user-attachments/assets/b7efda4a-9bfb-47cb-b912-491f3a9d06ea



### ③ 7 动态 + 8 静态 · 16.7 s

源码：`navrl-2d-sim/src/navrl_mixed_6robots.py`

<!-- 视频③粘贴处：把拖入 mp4 生成的 user-attachments 链接单独占一行放在下方 -->



https://github.com/user-attachments/assets/0d2bb2bb-2a88-4b45-84d2-4f686aacc127



> 视频未加载时可直接打开文件：[① 静态](navrl-2d-sim/media/navrl_style_6robots.mp4) · [② 动态](navrl-2d-sim/media/navrl_dynamic_6robots.mp4) · [③ 混合](navrl-2d-sim/media/navrl_mixed_6robots.mp4)

## 指标

| 版本 | 时长 | 到达时间差 | 机器人互撞 | 撞障碍 | 离障碍最近 | 侵入他人终点 |
|------|------|-----------|-----------|--------|-----------|--------------|
| ① 静态障碍 | 15.9 s | **0.00 s** | 0 | 0 | 0.46 m | 0 |
| ② 动态障碍 | 15.8 s | **0.00 s** | 0 | 0 | 0.09 m | 0 |
| ③ 混合障碍 | 16.7 s | **0.00 s** | 0 | 0 | 0.11 m | 0 |

指标由脚本运行时自动统计并在终端打印，可直接复现。

本轮修订（按课程反馈）：

- **动态障碍移动更快**：漂移角速度整体乘 `SPEED_UP`（模板 1.0 → 2.0 → **5.0**），幅度 `amp` 不变，因此首帧位置仍与模板一致，只是来回运动更频繁。峰值速度由约 0.16–0.26 m/s 提到 **0.80–1.27 m/s**。
- **六台机器人速度相近**：不再按各自剩余距离分配速度，改为统一巡航速度（静态版 1.90 m/s、动态版 2.50 m/s、混合版 2.90 m/s），路径长度差由终点前的集结点等待吸收，最后统一冲刺，到达时间差因此变为 0.00 s。
- **其余不变**：六台的起点、终点、15 / 7+8 个障碍的位置与半径、配色、图例与标题格式均与上一版一致；`SPEED_UP` 只放大角速度，`t = 0` 时偏移为 0，首帧画面与模板逐像素一致。

## 文件结构

```
├── README.md
└── navrl-2d-sim/
    ├── src/
    │   ├── navrl_style_6robots.py     # ① 静态障碍
    │   ├── navrl_dynamic_6robots.py   # ② 动态障碍
    │   └── navrl_mixed_6robots.py     # ③ 混合障碍
    └── media/                         # 成片 mp4 + 首帧预览 png
```

## 运行

```bash
# Ubuntu 22.04 已验证
sudo apt update && sudo apt install -y python3-numpy python3-matplotlib ffmpeg

cd navrl-2d-sim/src
python3 navrl_style_6robots.py          # 输出 navrl_style_6robots.mp4
python3 navrl_dynamic_6robots.py --gif  # 输出 gif
python3 navrl_mixed_6robots.py --show   # 实时窗口
```

Windows / macOS：`pip install numpy matplotlib imageio-ffmpeg` 即可；ffmpeg 不在 PATH 时，
在脚本中设置 `matplotlib.rcParams["animation.ffmpeg_path"]`。

## 方法要点

1. **感知**：每台机器人 72 束虚拟激光雷达（量程 4.5 m），对所有圆（障碍、其他机器人、他人终点）与场地边界求交，得到距离图。
2. **决策**：在 ±80° 内以 5° 为步长枚举航向，按代价函数择优 —— 惩罚前向净空不足、危险度、侧向过窄、偏离目标方向、转向幅度，并对"正朝自己靠近的其他机器人"加罚。
3. **统一速度**：所有机器人的名义速度都是同一个 `V_CRUISE`，只在净空不足时按同一规则临时减速，因此六台快慢一致；正前方有机器人时再减半。
4. **协同到达**：先各自导航到终点前 1.55 m 的集结点（集结点自动选取避开障碍与他人终点的方位），全部就位后以同一速度冲刺，路径长度差由等待时间吸收，故结束帧同时变为 6/6。
5. **终端收敛**：距目标 0.8 m 内切换为纯追踪，速度按剩余距离线性收敛，避免高速绕圈。
6. **动态障碍**：位置按 `amp·(1−cos(ω·SPEED_UP·t))` 沿 `dir` 方向漂移，`SPEED_UP = 5.0` 表示比模板快 5 倍（峰值速度 0.80–1.27 m/s）；`t = 0` 时偏移为 0，与模板首帧一致。

## 主要参数

| 参数 | 含义 | 值 |
|------|------|-----|
| `ROBOT_R` | 机器人半径 | 0.36 m |
| `V_CRUISE` | 六台统一巡航速度 | 1.90 / 2.50 / 2.90 m/s（静态 / 动态 / 混合） |
| `V_MAX` / `W_MAX` | 速度 / 角速度上限 | 3.20 m/s / 3.0 rad/s |
| `SPEED_UP` | 动态障碍速度倍率 | 5.0 |
| `GOAL_R` | 他人终点禁入半径 | 0.55 m |
| `SAFE_MARGIN` | 机器人间安全余量 | 0.45 m |
| `STAGE_DIST` | 集结点到终点的距离 | 1.55 m |
| `N_RAYS` / `MAX_RANGE` | 激光束数 / 量程 | 72 / 4.5 m |
| `DT` | 控制周期 | 0.1 s |

改路径只需修改各脚本 `ROBOTS` 中的 `start` 与 `goal`，集结点会自动重算。

## 说明

- 场景布局、配色、图例与标题格式参照课程提供的 NavRL 风格模板复刻，本仓库重点在自行实现的路径规划与多机协同逻辑。
- 动画按控制步线性插值到 30 fps，播放时长与画面上的 `Time` 一致。
- 若希望三个视频在 README 页面内直接播放（而非点击跳转），可在 GitHub 网页编辑本文件时把 mp4 拖入正文，
  GitHub 会自动上传并插入播放器链接。
