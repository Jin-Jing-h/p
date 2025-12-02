# ga_maze_adaptive.py
# -*- coding: utf-8 -*-
"""
用 A* 估计 L* 作为初始步长，并在进化过程中根据最好个体动态收缩/放宽 step。
TensorBoard 记录：hp/step, hp/pm, fitness/best|mean|median, best/sequence。
可视化：tensorboard --logdir runs --port 6006
"""

import random
import time
from collections import defaultdict
import numpy as np

from torch.utils.tensorboard import SummaryWriter


# ========== 工具：A*（4-邻接，1为墙/0为可走） ==========
def a_star(grid, start, goal):
    R, C = len(grid), len(grid[0])
    (sr, sc), (gr, gc) = start, goal

    def inb(r, c):
        return 0 <= r < R and 0 <= c < C

    def passable(r, c):
        return grid[r][c] == 0

    def h(r, c):
        return abs(r - gr) + abs(c - gc)  # 曼哈顿

    import heapq
    INF = 10**18
    g = [[INF] * C for _ in range(R)]
    parent = [[None] * C for _ in range(R)]

    if not (inb(sr, sc) and inb(gr, gc)) or not passable(sr, sc) or not passable(gr, gc):
        return None, float("inf"), 0

    pq = []
    g[sr][sc] = 0
    heapq.heappush(pq, (h(sr, sc), 0, sr, sc))
    expanded = 0
    dirs = [(1,0), (-1,0), (0,1), (0,-1)]

    while pq:
        f, gcost, r, c = heapq.heappop(pq)
        expanded += 1
        if (r, c) == (gr, gc):
            # 回溯路径
            path = []
            cr, cc = r, c
            while (cr, cc) is not None:
                path.append((cr, cc))
                pr = parent[cr][cc]
                if pr is None:
                    break
                cr, cc = pr
            path.reverse()
            return path, g[r][c], expanded

        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if inb(nr, nc) and passable(nr, nc):
                ng = gcost + 1
                if ng < g[nr][nc]:
                    g[nr][nc] = ng
                    parent[nr][nc] = (r, c)
                    heapq.heappush(pq, (ng + h(nr, nc), ng, nr, nc))

    return None, float("inf"), expanded


def shortest_len_via_astar(grid, start, goal):
    path, cost, _ = a_star(grid, start, goal)
    return (len(path) - 1) if path else None  # 步数=节点数-1


# ========== 迷宫与个体评估 ==========
def is_legal(rr, cc, Rn, Cn, grid):
    return (0 <= rr < Rn) and (0 <= cc < Cn) and (grid[rr][cc] == 0)


def evaluate(actions, grid, start, goal, step):
    """返回 (steps_used, repairs, loops, dist_end, reached, fitness)"""
    steps_used = 0     # 实际走了多少步（可能早停）
    repairs = 0        # 撞墙或越界后执行“替代修复”的次数
    loops = 0          # 重复访问格子（简单近似）
    dist_end = 0       # 终点的曼哈顿距离
    reached = False    # 是否到达
    fitness = 100

    # 方向编码
    U, R, D, L = 0, 1, 2, 3
    delta = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
    # 每个原方向的“替代顺序”（局部绕障）
    repair_order = {
        U: [L, R, D],
        R: [U, D, L],
        D: [R, L, U],
        L: [D, U, R],
    }

    Rn, Cn = len(grid), len(grid[0])
    (sr, sc), (gr, gc) = start, goal
    r, c = sr, sc

    visited_count = defaultdict(int)
    visited_count[(r, c)] = 1

    for a in actions[:step]:
        dr, dc = delta[a]
        nr, nc = r + dr, c + dc
        if not is_legal(nr, nc, Rn, Cn, grid):
            fixed = False
            for b in repair_order[a]:
                dr2, dc2 = delta[b]
                rr, cc = r + dr2, c + dc2
                if is_legal(rr, cc, Rn, Cn, grid):
                    nr, nc = rr, cc
                    repairs += 1
                    fixed = True
                    break
            if not fixed:
                nr, nc = r, c
                repairs += 1

        r, c = nr, nc
        steps_used += 1

        if visited_count[(r, c)] >= 1:
            loops += 1
        visited_count[(r, c)] += 1

        if (r, c) == (gr, gc):
            reached = True
            break

    dist_end = abs(r - gr) + abs(c - gc)
    fitness=(fitness-1.0*steps_used-0.8*repairs-1.0*loops-3.0*dist_end)/88
    #fitness=(fitness-3.0*dist_end)/100
    fitness=round(fitness, 2)
    return steps_used, repairs, loops, dist_end, reached, fitness


# ========== 个体与种群操作 ==========
def rand_individual(step):
    return [random.randint(0, 3) for _ in range(step)]


def init_population(step, P):
    return [rand_individual(step) for _ in range(P)]


def resize_individual(ind, new_step):
    n = len(ind)
    if n == new_step:
        return ind[:]
    if n > new_step:
        return ind[:new_step]
    return ind + [random.randint(0, 3) for _ in range(new_step - n)]


def eval_population(pop, grid, start, goal, step):
    best_ind = None
    best_stats = None
    best_fit = -10**9
    for ind in pop:
        stats = evaluate(ind, grid, start, goal, step)
        fit = stats[-1]
        if fit > best_fit:
            best_fit = fit
            best_ind = ind
            best_stats = stats
    return best_ind, best_stats


def tournament_select(step, pop, grid, start, goal, k):
    cand = random.sample(pop, k)
    best, best_fit = None, -10**9
    for ind in cand:
        fit = evaluate(ind, grid, start, goal, step)[-1]
        if fit > best_fit:
            best_fit, best = fit, ind
    return best[:]


def one_point_crossover(p1, p2, pc=0.9):
    n = len(p1)
    if n < 2 or random.random() > pc:
        return p1[:], p2[:]
    cut = random.randint(1, n - 1)
    return p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]


def mutate(child, pm):
    n = len(child)
    for i in range(n):
        if random.random() < pm:
            child[i] = (int(child[i]) + random.randint(1, 3)) % 4
    return child


def next_generation(pop, grid, start, goal, step, pm, pc=0.9, elite_ratio=0.08, k=3):
    scored = [(evaluate(ind, grid, start, goal, step)[-1], ind) for ind in pop]
    scored.sort(reverse=True, key=lambda x: x[0])
    elite_k = max(1, int(len(pop) * elite_ratio))
    elites = [ind[:] for _, ind in scored[:elite_k]]

    newp = elites[:]
    while len(newp) < len(pop):
        p1 = tournament_select(step, pop, grid, start, goal, k)
        p2 = tournament_select(step, pop, grid, start, goal, k)
        c1, c2 = one_point_crossover(p1, p2, pc=pc)
        c1 = mutate(c1, pm)
        c2 = mutate(c2, pm)
        newp.extend([c1, c2])
    return newp[:len(pop)]


# ========== 自适应步数（核心） ==========
def auto_update_step(prev_step, best_stats, L_star,
                     min_step=8, max_step=81, slack=2, grow=2):
    steps_used, repairs, loops, dist_end, reached, fitness = best_stats
    base = L_star if L_star is not None else (steps_used + dist_end)

    if reached:
        target = max(min_step, steps_used + slack)
        new_step = max(min_step, min(target, prev_step))
    else:
        target = int(np.ceil(1.5 * max(base, 1)))
        new_step = min(max_step, max(prev_step + grow, target, prev_step))
    return new_step
# ========== 主程序 ==========
def main():
    # --- 可改的超参 ---
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)

    # 迷宫（1=墙，0=路）
    grid = [
        [1,1,1,1,1,1,1,1,1],
        [1,0,0,0,1,0,0,1,1],
        [1,0,1,0,1,0,0,1,1],
        [1,0,1,0,0,0,0,1,1],
        [1,0,1,0,1,1,1,1,1],
        [1,0,0,0,1,0,0,1,1],
        [1,1,1,0,1,0,0,1,1],
        [1,0,0,0,0,0,0,0,1],
        [1,1,1,1,1,1,1,1,1],
    ]
    start = (1, 1)
    goal  = (7, 7)

    P = 80            # 种群规模
    k = 4             # 锦标赛规模
    pc = 0.9          # 交叉概率
    elite_ratio = 0.05
    max_gen = 50

    # --- 初始步长：用 A* 的 L* 估计 ---
    L_star = shortest_len_via_astar(grid, start, goal)
    #base_len = (L_star if L_star is not None else 12)
    base_len=2
    step = int(np.ceil(1.5 * base_len))   # 给探索留一点冗余
    step = max(8, min(81, step))          # 限制范围
    pm = 1.0 / step                        # 经典设置：期望每个体每代变异 ~1位

    # --- 初始化与日志 ---
    pop = init_population(step, P)
    run_name = f"GAstep88-{int(time.time())}"
    writer = SummaryWriter(log_dir=f"runs/{run_name}")

    # 记录超参
    writer.add_text("run/info", f"L*={L_star}, init_step={step}, P={P}, pc={pc}, elite={elite_ratio}", 0)

    for gen in range(max_gen):
        best_ind, best_stats = eval_population(pop, grid, start, goal, step)

        # 自适应步长
        new_step = auto_update_step(step, best_stats, L_star,
                                    min_step=8, max_step=81, slack=2, grow=2)
        if new_step != step:
            step = new_step
            pm = 1.0 / step
            pop = [resize_individual(ind, step) for ind in pop]

        # 生成下一代（显式传入最新 step/pm）
        pop = next_generation(pop, grid, start, goal,
                              step=step, pm=pm, pc=pc, elite_ratio=elite_ratio, k=k)

        # 统计与记录
        fits = [evaluate(ind, grid, start, goal, step)[-1] for ind in pop]
        best_fit = best_stats[-1]
        mean_fit = float(sum(fits) / len(fits))
        median_fit = float(np.median(fits))

        writer.add_scalar("hp/step", step, gen)
        writer.add_scalar("hp/pm", pm, gen)

        writer.add_scalar("fitness/best", best_fit, gen)
        writer.add_scalar("fitness/mean", mean_fit, gen)
        writer.add_scalar("fitness/median", median_fit, gen)
        writer.add_scalars("fitness/group", {"best": best_fit, "mean": mean_fit, "median": median_fit}, gen)

        # 记录当代最优个体序列（便于回放/复现实验）
        writer.add_text("best/sequence", str(best_ind), gen)
  
        # 简单控制台输出
        #if gen % 20 == 0 or gen == max_gen - 1:
        steps_used, repairs, loops, dist_end, reached,fitness = best_stats
        print(f"[Gen {gen:03d}] step={step:02d} pm={pm:.4f}  "
                f"best_fit={best_fit:6.1f}  reached={reached}  "
                f"steps_used={steps_used} dist_end={dist_end} fitness={fitness}")

    writer.close()
    print(f"Done. TensorBoard logdir = runs/{run_name}")


if __name__ == "__main__":
    main()


