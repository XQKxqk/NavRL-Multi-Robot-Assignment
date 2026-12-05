#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NavRL 风格 · 六机器人躲避动态障碍（模板 v2：15 个橙色动态障碍）

场景取自模板视频（720×720 / 30fps / 14s）：
    场地 36×36 m，15 个橙色动态障碍（漂移速度约为模板的 2 倍），6 台机器人，目标用同色星标表示
本版重做的只有“路径”：
    1. 六台机器人避障前进，障碍是动的，每 0.1 s 重新感知
    2. 六台使用同一巡航速度（V_CRUISE），速度彼此相近
    3. 全程不进入其他机器人的终点（禁入圆）
    3. 两段式协同：先各自驶到终点前的集结点，全部就位后统一起跑冲刺，
       使六台在同一时刻抵达（到达时间差 < 0.3 s）

依赖：sudo apt install -y python3-numpy python3-matplotlib ffmpeg
用法：
    python3 navrl_dynamic_6robots.py           # 输出 mp4
    python3 navrl_dynamic_6robots.py --gif     # 输出 gif
    python3 navrl_dynamic_6robots.py --show    # 实时窗口
"""

import argparse

import numpy as np
import matplotlib

# ---------------------------------------------------------------- 场景（模板还原）
LIM = 18.0
ROBOT_R = 0.36

# 障碍：基准位置取自模板首帧，amp/dir/omega 决定漂移幅度、方向与角速度
OBSTACLES = [
    dict(p=(5.80, 4.65), r=0.76, amp=0.55, dir=0.4, omega=0.42),
    dict(p=(-13.60, 8.59), r=0.74, amp=0.60, dir=2.1, omega=0.36),
    dict(p=(-1.13, -5.57), r=0.72, amp=0.50, dir=5.0, omega=0.48),
    dict(p=(-13.43, 12.49), r=0.72, amp=0.45, dir=1.2, omega=0.40),
    dict(p=(-0.55, 4.31), r=0.70, amp=0.55, dir=3.4, omega=0.44),
    dict(p=(12.69, 4.59), r=0.68, amp=0.60, dir=4.3, omega=0.38),
    dict(p=(9.26, -1.41), r=0.64, amp=0.50, dir=0.9, omega=0.50),
    dict(p=(6.62, 0.26), r=0.59, amp=0.40, dir=2.8, omega=0.46),
    dict(p=(8.89, 8.94), r=0.60, amp=0.50, dir=5.6, omega=0.42),
    dict(p=(-10.19, -5.14), r=0.56, amp=0.55, dir=1.7, omega=0.40),
    dict(p=(2.49, 5.47), r=0.56, amp=0.45, dir=3.9, omega=0.52),
    dict(p=(4.72, -5.46), r=0.56, amp=0.50, dir=0.2, omega=0.44),
    dict(p=(10.53, 10.72), r=0.55, amp=0.55, dir=2.4, omega=0.38),
    dict(p=(-8.96, 12.79), r=0.55, amp=0.50, dir=4.8, omega=0.46),
    dict(p=(-11.20, 15.40), r=0.60, amp=0.45, dir=1.0, omega=0.40),  # 模板中被图例挡住那颗
]

ROBOTS = [
    dict(name="Robot 1", start=(11.46, -0.09), goal=(-7.97, -6.78), color="#2e78b5"),
    dict(name="Robot 2", start=(6.21, -9.75), goal=(-10.37, 1.60), color="#d9544d"),
    dict(name="Robot 3", start=(-6.94, -11.42), goal=(-4.50, 9.49), color="#2f9140"),
    dict(name="Robot 4", start=(-13.15, 0.86), goal=(8.43, 6.33), color="#9469bd"),
    dict(name="Robot 5", start=(-6.50, 11.55), goal=(9.89, -3.54), color="#1eb8d2"),
    dict(name="Robot 6", start=(5.91, 10.55), goal=(2.65, -10.11), color="#e58cbf"),
]

SAFE_MARGIN = 0.45          # 机器人之间额外余量
GOAL_R = 0.55               # 他人终点禁入半径
GOAL_BUFFER = 0.05
OBST_BUFFER = 0.10

STAGE_DIST = 1.55           # 集结点到终点的距离
STAGE_TOL = 0.16            # 判定“已就位”
V_CRUISE = 2.50             # 六台统一的巡航速度 (m/s)
V_DASH = V_CRUISE           # 冲刺段也是同一速度

# ---------------- 本轮修订（按老师意见）----------------
# 动态障碍的漂移角速度整体放大 SPEED_UP 倍 → 移动更快；
# 幅度 amp 不变，所以 t=0 时位置仍与模板首帧完全一致。
SPEED_UP = 5.0              # 原版 1.0 → 2.0 → 5.0（本轮再加快）

MAX_RANGE = 4.5
N_RAYS = 72
DT = 0.1
V_MAX = 3.20
W_MAX = 3.0
V_SLOW_BEST = 1.0
V_SLOW_FRONT = 0.95
ARRIVE_TOL = 0.07


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def obstacle_at(t):
    """第 t 秒的障碍位置；t=0 时与模板首帧严格一致（相位从 0 开始）。"""
    out = []
    for ob in OBSTACLES:
        off = ob["amp"] * (1.0 - np.cos(ob["omega"] * SPEED_UP * t))
        out.append((ob["p"][0] + off * np.cos(ob["dir"]),
                    ob["p"][1] + off * np.sin(ob["dir"]),
                    ob["r"]))
    return out


def staging_points():
    """终点前 STAGE_DIST 的集结点，尽量避开障碍与他人终点。"""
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
            clear = min(np.hypot(p[0] - ob["p"][0], p[1] - ob["p"][1])
                        - ob["r"] - ob["amp"] for ob in OBSTACLES)
            others = min((np.linalg.norm(p - np.array(q["goal"]))
                          for j, q in enumerate(ROBOTS) if j != i), default=9.9)
            if clear > 0.55 and others > 1.3:
                best = p
                break
        pts.append(best if best is not None else g + STAGE_DIST * u)
    return pts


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

        hazard = max(0.0, 1.0 - (clearance - ROBOT_R) / 0.30)

        cost = (10.0 * max(0.0, 1.80 - clearance)
                + 70.0 * hazard
                + 3.5 * max(0.0, 1.3 - side)
                + 1.5 * abs(wrap(heading - goal_ang))
                + 0.8 * abs(delta))

        for q in others:
            d = float(np.linalg.norm(q - p))
            if d < 1.9:
                bearing = np.arctan2(q[1] - p[1], q[0] - p[0])
                align = max(0.0, float(np.cos(wrap(heading - bearing))))
                cost += 6.0 * max(0.0, 1.6 - d) * align

        if cost < best_cost:
            best_cost, best_heading, best_clear = cost, heading, clearance

    front = ranges[np.abs(wrap(angles - theta)) < np.deg2rad(50.0)]
    front_clear = float(front.min()) if front.size else MAX_RANGE

    v_lim = min(np.clip((best_clear - ROBOT_R) / V_SLOW_BEST, 0.28, 1.0),
                np.clip((front_clear - ROBOT_R) / V_SLOW_FRONT, 0.28, 1.0))
    v = V_MAX * speed_scale * v_lim

    for q in others:
        d = np.linalg.norm(q - p)
        if d < 1.9:
            bearing = np.arctan2(q[1] - p[1], q[0] - p[0])
            if abs(wrap(bearing - theta)) < np.deg2rad(40.0):
                v *= 0.5

    w = np.clip(wrap(best_heading - theta) / DT, -W_MAX, W_MAX)
    return v, w


# ---------------------------------------------------------------- 仿真
def simulate(max_steps=320, verbose=True):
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
        obst = obstacle_at(t)
        history.append(([q.copy() for q in p], list(theta), t, obst))
        if all(done):
            break

        # 全部就位 → 统一起跑
        if phase == 0:
            if all(np.linalg.norm(p[i] - stage[i]) < STAGE_TOL for i in range(n)) or t > 22.0:
                phase = 1
                dash_t = t

        actions = []
        for i in range(n):
            if done[i]:
                actions.append((0.0, 0.0))
                continue

            circles = [(cx, cy, r + ROBOT_R + OBST_BUFFER) for cx, cy, r in obst]
            circles += [(p[j][0], p[j][1], ROBOT_R + SAFE_MARGIN)
                        for j in range(n) if j != i]
            circles += [(goal[j][0], goal[j][1], GOAL_R + ROBOT_R + GOAL_BUFFER)
                        for j in range(n) if j != i]

            if phase == 0:
                target = stage[i]
                staged = np.linalg.norm(p[i] - target) < STAGE_TOL
            else:
                target = goal[i]
                staged = False

            if staged:                            # 已就位：原地等
                actions.append((0.0, 0.0))
                continue

            ranges, angles = sense(p[i], theta[i], circles)
            remain = float(np.linalg.norm(target - p[i]))

            if phase == 1:                        # 冲刺段
                scale = V_CRUISE / V_MAX
            else:                                 # 巡航段：同一速度
                scale = V_CRUISE / V_MAX

            v, w = choose_action(p[i], theta[i], ranges, angles, target,
                                 [p[j] for j in range(n) if j != i], scale)

            if remain < 0.8:
                err = wrap(np.arctan2(target[1] - p[i][1], target[0] - p[i][0]) - theta[i])
                w = np.clip(3.0 * err, -W_MAX, W_MAX)
                if phase == 1:
                    v = min(v, max(0.15, remain * 2.4), V_DASH)
                else:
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

        obst_now = obstacle_at(t + DT)
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(p[i] - p[j]) < 2 * ROBOT_R - 1e-3:
                    stats["coll"] += 1
            for cx, cy, r in obst_now:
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

    if verbose:
        print(f"步数 {len(history)} | 机器人间碰撞 {stats['coll']} 次")
        print(f"撞障碍 {stats['obst']} 次 | 最小离障碍 {stats['min_gap']:.2f} m")
        print(f"侵入他人终点 {stats['goalhit']} 次 | 最小离他人终点 {stats['min_goal']:.2f} m")
        for i, r in enumerate(ROBOTS):
            print(f"  {r['name']}: 到达 "
                  + ("未到达" if arrival[i] is None else f"{arrival[i]:.2f}s"))
        ts = [a for a in arrival if a is not None]
        if len(ts) == n:
            print(f"  最大到达时间差 {max(ts) - min(ts):.2f} s")
        if dash_t is not None:
            print(f"  起跑时刻 {dash_t:.2f} s")
    return history


# ---------------------------------------------------------------- 绘图（模板风格）
def animate(history, out_path, fps=30, dpi=100, sub=3):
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

    obst_patches = []
    for cx, cy, r in history[0][3]:
        c = Circle((cx, cy), r, color="#fca82a", zorder=2)
        ax.add_patch(c)
        obst_patches.append(c)

    for cfg in ROBOTS:
        ax.plot(*cfg["goal"], marker="*", ms=11, color=cfg["color"],
                mec="none", zorder=3)

    balls, trails = [], []
    for cfg in ROBOTS:
        tr, = ax.plot([], [], "-", lw=1.4, color=cfg["color"], alpha=0.85, zorder=4)
        ball = Circle((0, 0), ROBOT_R, color=cfg["color"], zorder=6)
        ax.add_patch(ball)
        balls.append(ball)
        trails.append(tr)

    handles = [Line2D([], [], marker="o", ls="", color=c["color"],
                      markersize=8, label=c["name"]) for c in ROBOTS]
    handles.append(Line2D([], [], marker="o", ls="", color="#fca82a",
                          markersize=8, label="Dynamic obstacle"))
    handles.append(Line2D([], [], marker="o", ls="", color="0.62",
                          markersize=8, label="Static obstacle"))
    ax.legend(handles=handles, loc="upper left", fontsize=10, frameon=True,
              facecolor="white", framealpha=1.0, edgecolor="0.55")

    title = ax.set_title("", fontsize=11)

    frames = []
    for k in range(len(history) - 1):
        p0, _, t0, o0 = history[k]
        p1, _, _, o1 = history[k + 1]
        for s in range(sub):
            a = s / sub
            ps = [np.asarray(p0[i]) * (1 - a) + np.asarray(p1[i]) * a
                  for i in range(len(ROBOTS))]
            os_ = [((o0[i][0] * (1 - a) + o1[i][0] * a),
                    (o0[i][1] * (1 - a) + o1[i][1] * a),
                    o0[i][2]) for i in range(len(o0))]
            frames.append((ps, os_, t0 + a * DT, k))
    frames.append((history[-1][0], history[-1][3], history[-1][2], len(history) - 1))

    def update(k):
        ps, os_, t, step = frames[k]
        for i, q in enumerate(ps):
            balls[i].center = (float(q[0]), float(q[1]))
            pts = np.array([fr[0][i] for fr in frames[:k + 1]])
            trails[i].set_data(pts[:, 0], pts[:, 1])
        for i, (cx, cy, r) in enumerate(os_):
            obst_patches[i].center = (cx, cy)
            obst_patches[i].radius = r
        reached = sum(1 for i, q in enumerate(ps)
                      if np.linalg.norm(np.asarray(q) - np.array(ROBOTS[i]["goal"])) < 0.12)
        title.set_text(f"NavRL6 | Multi-Robot {len(OBSTACLES)} Dynamic Obstacles | "
                       f"step {step} | Time {t:.2f}s | reached {reached}/6")
        return obst_patches + balls + trails + [title]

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
    out = args.out or ("navrl_dynamic_6robots.gif" if args.gif
                       else "navrl_dynamic_6robots.mp4")
    animate(history, out)

    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()