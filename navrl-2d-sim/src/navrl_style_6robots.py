#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NavRL 风格 · 六机器人协同避障（模板复刻 + 同步到达）

场景取自模板视频：
    场地 36×36 m，15 个静态障碍，6 台机器人，目标用星标表示
本版重做的部分只有“路径”：
    1. 六台机器人避障前进，且全程不进入其他机器人的终点（禁入圆）
    2. 六台使用同一巡航速度（V_CRUISE），先各自驶到终点前的集结点，
       全部就位后统一冲刺，因此到达时刻一致、且彼此速度相近

运行环境：Ubuntu 22.04 / Python 3.10
依赖：sudo apt install -y python3-numpy python3-matplotlib ffmpeg
用法：
    python3 navrl_style_6robots.py            # 输出 mp4
    python3 navrl_style_6robots.py --gif      # 输出 gif
    python3 navrl_style_6robots.py --show     # 实时窗口
"""

import argparse

import numpy as np
import matplotlib

# ---------------------------------------------------------------- 场景（模板还原）
LIM = 18.0                       # 场地半边长

OBSTACLES = [                    # (x, y, 半径)
    (1.99, 10.28, 0.53),
    (-14.18, 8.92, 0.68),
    (13.56, 8.25, 0.68),
    (10.74, 4.02, 0.65),
    (-12.80, 3.26, 0.56),
    (-7.58, 2.82, 0.49),
    (0.40, 0.09, 0.54),
    (-9.88, -3.26, 0.48),
    (3.04, -4.00, 0.68),
    (4.03, -7.01, 0.48),
    (-16.55, -8.15, 0.39),
    (-0.99, -12.09, 0.66),
    (10.01, -12.90, 0.75),
    (3.53, -14.19, 0.54),
    (-8.00, 13.20, 0.55),
]

ROBOTS = [
    dict(name="Robot 1", start=(12.50, -0.90), goal=(-6.42, -8.26), color="#2e78b5"),
    dict(name="Robot 2", start=(6.57, -10.12), goal=(-10.21, 2.45), color="#d85450"),
    dict(name="Robot 3", start=(-6.58, -11.34), goal=(-2.65, 10.23), color="#4c9a3f"),
    dict(name="Robot 4", start=(-13.24, -0.57), goal=(7.62, 7.20), color="#9469bd"),
    dict(name="Robot 5", start=(-5.50, 10.70), goal=(9.18, -5.14), color="#4cc0d8"),
    dict(name="Robot 6", start=(5.79, 11.00), goal=(1.26, -10.41), color="#e58cbf"),
]

ROBOT_R = 0.34
SAFE_MARGIN = 0.45          # 机器人之间额外余量
GOAL_R = 0.55               # 他人终点禁入半径
GOAL_BUFFER = 0.35          # 感知时给禁入圆再留的余量
OBST_BUFFER = 0.12          # 感知时给静态障碍再留的余量

MAX_RANGE = 4.5
N_RAYS = 72
DT = 0.1
V_MAX = 3.20
W_MAX = 3.0
ARRIVE_TOL = 0.06

# ---------------- 本轮修订（按老师意见）----------------
# 1) 六台机器人改用同一巡航速度，不再按各自剩余距离分配速度
V_CRUISE = 1.90             # 统一巡航速度 (m/s)，六台完全相同
# 2) 两段式协同：先各自驶到终点前的集结点，全部就位后统一起跑冲刺
STAGE_DIST = 1.55           # 集结点到终点的距离 (m)
STAGE_TOL = 0.16            # 判定“已就位”的容差 (m)


def staging_points():
    """各终点前 STAGE_DIST 处的集结点，尽量避开障碍与他人终点。"""
    pts = []
    for i, r in enumerate(ROBOTS):
        g = np.array(r["goal"], dtype=float)
        s = np.array(r["start"], dtype=float)
        u = s - g
        u /= max(np.linalg.norm(u), 1e-6)
        best = None
        for deg in (0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100, 140, -140, 180):
            a = np.deg2rad(deg)
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            p = g + STAGE_DIST * (rot @ u)
            if abs(p[0]) > LIM - 0.7 or abs(p[1]) > LIM - 0.7:
                continue
            clear = min(np.hypot(p[0] - ox, p[1] - oy) - orr for ox, oy, orr in OBSTACLES)
            others = min((np.linalg.norm(p - np.array(q["goal"]))
                          for j, q in enumerate(ROBOTS) if j != i), default=9.9)
            if clear > 0.55 and others > 1.3:
                best = p
                break
        pts.append(best if best is not None else g + STAGE_DIST * u)
    return pts


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------- 激光
def raycast(p, direction, circles):
    best = MAX_RANGE
    for cx, cy, r in circles:
        oc = np.array([cx, cy]) - p
        b = float(np.dot(direction, oc))
        if b < 0.0:
            continue
        cc = float(np.dot(oc, oc)) - r * r
        disc = b * b - cc
        if disc < 0.0:
            continue
        t = b - np.sqrt(disc)
        if 0.0 <= t < best:
            best = t
    for i in range(2):
        if abs(direction[i]) > 1e-9:
            for bound in (-LIM, LIM):
                t = (bound - p[i]) / direction[i]
                if 0.0 < t < best:
                    best = t
    return best


def sense(p, theta, circles):
    angles = theta + np.linspace(-np.pi, np.pi, N_RAYS, endpoint=False)
    ranges = np.array([raycast(p, np.array([np.cos(a), np.sin(a)]), circles)
                       for a in angles])
    return ranges, angles


# ---------------------------------------------------------------- 控制器
def choose_action(p, theta, ranges, angles, goal, others, speed_scale):
    goal_ang = np.arctan2(goal[1] - p[1], goal[0] - p[0])

    best_cost, best_heading, best_clear = np.inf, theta, MAX_RANGE
    for delta in np.deg2rad(np.arange(-80.0, 80.5, 5.0)):
        heading = wrap(theta + delta)

        diff = np.abs(wrap(angles - heading))
        cone = ranges[diff < np.deg2rad(12.0)]
        clearance = float(cone.min()) if cone.size else MAX_RANGE

        wide = ranges[diff < np.deg2rad(35.0)]
        side = float(wide.min()) if wide.size else MAX_RANGE

        hazard = max(0.0, 1.0 - (clearance - ROBOT_R) / 0.28)

        cost = (9.0 * max(0.0, 1.60 - clearance)
                + 60.0 * hazard
                + 3.0 * max(0.0, 1.1 - side)
                + 1.5 * abs(wrap(heading - goal_ang))
                + 0.8 * abs(delta))

        for q in others:
            d = float(np.linalg.norm(q - p))
            if d < 1.8:
                bearing = np.arctan2(q[1] - p[1], q[0] - p[0])
                align = max(0.0, float(np.cos(wrap(heading - bearing))))
                cost += 6.0 * max(0.0, 1.5 - d) * align

        if cost < best_cost:
            best_cost, best_heading, best_clear = cost, heading, clearance

    front = ranges[np.abs(wrap(angles - theta)) < np.deg2rad(50.0)]
    front_clear = float(front.min()) if front.size else MAX_RANGE

    v_lim = min(np.clip((best_clear - ROBOT_R) / 1.2, 0.30, 1.0),
                np.clip((front_clear - ROBOT_R) / 1.1, 0.30, 1.0))
    v = V_MAX * speed_scale * v_lim

    for q in others:
        d = np.linalg.norm(q - p)
        if d < 1.8:
            bearing = np.arctan2(q[1] - p[1], q[0] - p[0])
            if abs(wrap(bearing - theta)) < np.deg2rad(40.0):
                v *= 0.5

    w = np.clip(wrap(best_heading - theta) / DT, -W_MAX, W_MAX)
    return v, w


# ---------------------------------------------------------------- 仿真
def simulate(max_steps=320):
    n = len(ROBOTS)
    stage = staging_points()
    p = [np.array(r["start"], dtype=float) for r in ROBOTS]
    goal = [np.array(r["goal"], dtype=float) for r in ROBOTS]
    theta = [np.arctan2(goal[i][1] - p[i][1], goal[i][0] - p[i][0]) for i in range(n)]

    done = [False] * n
    arrival = [None] * n
    stats = dict(coll=0, obst=0, goalhit=0, min_gap=np.inf, min_goal=np.inf)
    history = []
    phase = 0
    dash_t = None

    for step in range(max_steps):
        t = step * DT
        history.append(([q.copy() for q in p], list(theta), t,
                        sum(1 for d in done if d)))
        if all(done):
            break

        # 六台全部抵达集结点 → 统一起跑
        if phase == 0:
            if (all(np.linalg.norm(p[i] - stage[i]) < STAGE_TOL for i in range(n))
                    or t > 24.0):
                phase = 1
                dash_t = t

        actions = []
        for i in range(n):
            if done[i]:
                actions.append((0.0, 0.0))
                continue

            circles = [(cx, cy, r + ROBOT_R + OBST_BUFFER) for cx, cy, r in OBSTACLES]
            circles += [(p[j][0], p[j][1], ROBOT_R + SAFE_MARGIN)
                        for j in range(n) if j != i]
            circles += [(goal[j][0], goal[j][1], GOAL_R + ROBOT_R + GOAL_BUFFER)
                        for j in range(n) if j != i]

            target = stage[i] if phase == 0 else goal[i]
            if phase == 0 and np.linalg.norm(p[i] - target) < STAGE_TOL:
                actions.append((0.0, 0.0))      # 已就位：原地等待
                continue

            ranges, angles = sense(p[i], theta[i], circles)
            remain = float(np.linalg.norm(target - p[i]))

            # 统一巡航速度：六台速度相同，路径长度差由集结点等待吸收
            speed_scale = V_CRUISE / V_MAX
            v, w = choose_action(p[i], theta[i], ranges, angles, target,
                                 [p[j] for j in range(n) if j != i], speed_scale)

            # 末段 0.8 m 用纯追踪贴住目标点
            if remain < 0.8:
                err = wrap(np.arctan2(target[1] - p[i][1], target[0] - p[i][0]) - theta[i])
                w = np.clip(3.0 * err, -W_MAX, W_MAX)
                v = min(v, max(0.12, remain * 2.2))
            actions.append((v, w))

        for i in range(n):
            if done[i]:
                continue
            v, w = actions[i]
            theta[i] = wrap(theta[i] + w * DT)
            p[i] = p[i] + v * DT * np.array([np.cos(theta[i]), np.sin(theta[i])])
            p[i] = np.clip(p[i], -LIM + ROBOT_R, LIM - ROBOT_R)

            if np.linalg.norm(goal[i] - p[i]) < ARRIVE_TOL:
                done[i] = True
                arrival[i] = round(step * DT, 2)

        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(p[i] - p[j]) < 2 * ROBOT_R - 1e-3:
                    stats["coll"] += 1
            for cx, cy, r in OBSTACLES:
                gap = np.hypot(p[i][0] - cx, p[i][1] - cy) - (r + ROBOT_R)
                stats["min_gap"] = min(stats["min_gap"], gap)
                if gap < 1e-3:
                    stats["obst"] += 1
            for j in range(n):
                if j == i:
                    continue
                ggap = np.linalg.norm(p[i] - goal[j]) - (GOAL_R + ROBOT_R)
                stats["min_goal"] = min(stats["min_goal"], ggap)
                if ggap < 1e-3:
                    stats["goalhit"] += 1

    print(f"步数 {len(history)} | 机器人间碰撞 {stats['coll']} 次")
    print(f"撞静态障碍 {stats['obst']} 次 | 最小离障碍 {stats['min_gap']:.2f} m")
    print(f"侵入他人终点 {stats['goalhit']} 次 | 最小离他人终点 {stats['min_goal']:.2f} m")
    for i, r in enumerate(ROBOTS):
        t = "未到达" if arrival[i] is None else f"{arrival[i]:.2f}s"
        print(f"  {r['name']}: 到达 {t}")
    ts = [a for a in arrival if a is not None]
    if len(ts) == n:
        print(f"  最大到达时间差 {max(ts) - min(ts):.2f} s")
    if dash_t is not None:
        print(f"  起跑时刻 {dash_t:.2f} s（六台统一巡航速度 {V_CRUISE:.2f} m/s）")
    return history


# ---------------------------------------------------------------- 绘图（模板风格）
def animate(history, out_path, fps=30, dpi=100, sub=3):
    """sub：每个控制步插值出的帧数，使 30fps 播放时长与仿真时间一致。"""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.10)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.grid(True, color="0.88", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")

    for cx, cy, r in OBSTACLES:
        ax.add_patch(Circle((cx, cy), r, color="0.62", zorder=2))
    for cfg in ROBOTS:
        ax.plot(*cfg["goal"], marker="*", ms=11, color=cfg["color"],
                mec="none", zorder=3)

    trails_w, trails_v = [], []
    balls = []
    for cfg in ROBOTS:
        tr, = ax.plot([], [], "-", lw=1.4, color=cfg["color"], alpha=0.85, zorder=4)
        ball = Circle((0, 0), ROBOT_R, color=cfg["color"], zorder=6)
        ax.add_patch(ball)
        balls.append(ball)
        trails_w.append(tr)

    handles = [Line2D([], [], marker="o", ls="", color=c["color"],
                      markersize=8, label=c["name"]) for c in ROBOTS]
    handles.append(Line2D([], [], marker="o", ls="", color="#f5a623",
                          markersize=8, label="Dynamic obstacle"))
    handles.append(Line2D([], [], marker="o", ls="", color="0.62",
                          markersize=8, label="Static obstacle"))
    ax.legend(handles=handles, loc="upper left", fontsize=10, frameon=True,
              facecolor="white", framealpha=1.0, edgecolor="0.55")

    title = ax.set_title("", fontsize=11)

    # 控制步 → 平滑帧（线性插值），让 30fps 播放与 Time 同步
    frames = []
    for k in range(len(history) - 1):
        p0, _, t0, _ = history[k]
        p1, _, _, _ = history[k + 1]
        for s in range(sub):
            a = s / sub
            frames.append(([np.asarray(p0[i]) * (1 - a) + np.asarray(p1[i]) * a
                            for i in range(len(ROBOTS))], t0 + a * DT, k))
    frames.append((history[-1][0], history[-1][2], len(history) - 1))

    def update(k):
        ps, t, step = frames[k]
        for i, q in enumerate(ps):
            balls[i].center = (float(q[0]), float(q[1]))
            pts = np.array([fr[0][i] for fr in frames[:k + 1]])
            trails_w[i].set_data(pts[:, 0], pts[:, 1])
        reached = sum(1 for i, q in enumerate(ps)
                      if np.linalg.norm(np.asarray(q) - np.array(ROBOTS[i]["goal"])) < 0.12)
        title.set_text(f"NavRL6 | Multi-Robot {len(OBSTACLES)} Static Obstacles | "
                       f"step {step} | Time {t:.2f}s | reached {reached}/6")
        return balls + trails_w + [title]

    anim = FuncAnimation(fig, update, frames=len(frames),
                         interval=1000 / fps, blit=False)

    if out_path.endswith(".gif"):
        anim.save(out_path, writer="pillow", fps=fps, dpi=dpi)
    else:
        anim.save(out_path, writer="ffmpeg", fps=fps, dpi=dpi)
    print(f"已保存：{out_path}")
    return anim


# ---------------------------------------------------------------- 入口
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")

    history = simulate()
    out = args.out or ("navrl_style_6robots.gif" if args.gif
                       else "navrl_style_6robots.mp4")
    animate(history, out)

    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()