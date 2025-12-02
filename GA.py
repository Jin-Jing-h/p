from collections import defaultdict
import random
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

import time



step=int(12*1.5)#冗余的步数
pm=1/step#变异
P=60#族群
k=4#锦标赛
grid=[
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
best_hist = []
mean_hist = []
gen_hist  = []
median_hist = []
exp = f"GA100-{int(time.time())}"
writer = SummaryWriter(log_dir=f"runs/{exp}")  # 每次运行独立目录
def evaluate(actions,grid, start, goal,step):
    steps_used=0#使用的步数
    repairs=0#撞墙
    loops=0#出现来回走动的情况（扣分）
    dist_end=0#距离终点的距离
    reached=False
    fitness=0#得分
    #4个方向
    U=0
    R=1
    D=2
    L=3
    #单步位移
    delta={0:(-1,0), 1:(0,1), 2:(1,0), 3:(0,-1)}
    #修复：每个原方向的“替代顺序”
    repair_order={
        U:[L,R,D],
        R:[U,D,L],
        D:[R,L,U],
        L:[D,U,R],
    }
    Rn,Cn=len(grid), len(grid[0])
    sr,sc=start
    gr,gc=goal
    r,c=sr,sc
    # 访问这个格子的计数（用于计算loops）
    visited_count=defaultdict(int)
    visited_count[(r,c)]=1   
# 逐个动作（早停：到达就 break）
    for a in actions[:step]:
        # 原动作尝试
        dr,dc=delta[a]
        nr,nc=r+dr,c+dc
        if not is_legal(nr,nc,Rn,Cn,grid):
            #进入修复：按替代顺序找最近合法方向
            fixed = False
            for b in repair_order[a]:
                dr2,dc2=delta[b]
                rr,cc=r+dr2,c+dc2
                if is_legal(rr, cc,Rn,Cn,grid):
                    nr,nc =rr,cc
                    repairs += 1        # 计一次修复
                    fixed=True
                    break
            if not fixed:
                # 三个替代都不合法（极端边角）：原地不动，也算一次修复
                nr,nc =r,c
                repairs+= 1
        # 执行一步并更新统计
        r,c=nr,nc
        steps_used+=1
        if visited_count[(r,c)]>=1:
            loops+=1
        visited_count[(r,c)]+=1
        #到达立即早停
        if (r,c)==(gr,gc):
            reached = True
            break
    #最后没有到达时曼哈顿距离
    dist_end = abs(r-gr)+abs(c-gc)
    #如果到达100分
    if reached:
        fitness=100
    else:
        fitness=0
    #fitness=(fitness-1.0*steps_used-0.8*repairs-1.0*loops-3.0*dist_end)/88
    fitness=(fitness-3.0*dist_end)/100
    fitness = round(fitness, 2)
    return steps_used, repairs, loops, dist_end, reached, fitness
#检查是否撞墙或者越界了
def is_legal(rr, cc,Rn,Cn,grid):
        return (0<=rr<Rn)and(0<=cc<Cn)and (grid[rr][cc]==0)

def rand_individual(step):
    #生成一条随机动作序列
    return [random.randint(0, 3) for _ in range(step)]

def init_population(step,P):
    return [rand_individual(step) for _ in range(P)]

def eval_population(pop, grid, start, goal):
    # 返回 (best_ind, best_stats)，其中 best_stats = (steps_used, repairs, loops, dist, reached, fitness)
    best_ind=None
    best_stats=None
    best_fit=-10**9
    for ind in pop:
        stats=evaluate(ind, grid, start, goal, step)
        fit=stats[-1]
        if fit>best_fit:
            best_fit=fit
            best_ind=ind
            best_stats=stats
    return best_ind, best_stats
#锦标赛
def tournament_select(step,pop,grid,start,goal,k):
    # 随机抽 k 个候选
    cand=random.sample(pop, k)
    # 选出适应度最高的
    best=None
    best_fit=-10**9
    for ind in cand:
        fit=evaluate(ind, grid, start, goal, step)[-1]
        if fit>best_fit:
            best_fit = fit
            best = ind
    return best[:]
#一点交叉
def one_point_crossover(p1, p2, pc=0.9):#交叉的概率为0.9
    n = len(p1)
    if random.random() > pc:
        return p1[:], p2[:]             # 不交叉，直接复制
    #随机切一刀
    cut = random.randint(1, n-1)        # 切点在 [1, n-1)
    c1 = p1[:cut] + p2[cut:]
    c2 = p2[:cut] + p1[cut:]
    return c1, c2
#变异
def mutate(child, pm):
    n = len(child)
    for i in range(n):
        if random.random() < pm:
            child[i] = (int(child[i]) + random.randint(1,3))%4  # 改成不同的方向
    return child

def next_generation(pop, grid, start, goal, step, pm, pc=0.9,elite_ratio=0.08):
    #评估并排序
    scored = [(evaluate(ind, grid, start, goal, step=step)[-1], ind) for ind in pop]
    scored.sort(reverse=True, key=lambda x: x[0])
    #精英保留
    elite_k = max(1, int(len(pop) * elite_ratio))
    elites = [ind[:] for _,ind in scored[:elite_k]]
    #生成其余个体
    new=elites[:]
    while len(new)<len(pop):
        p1=tournament_select(step,pop,grid,start,goal,k)
        p2=tournament_select(step,pop,grid,start,goal,k)
        c1,c2=one_point_crossover(p1,p2,pc=pc)
        c1=mutate(c1,pm=pm)
        c2=mutate(c2,pm=pm)
        new.extend([c1, c2])
    return new[:len(pop)]


if __name__=="__main__":
    best = [2,2,2,2, 1,1, 2,2, 1,1,1,1] + [0]*6
    rand_seq = [random.randint(0,3) for _ in range(20)]
    
    steps_used, repairs, loops, dist_end, reached, fitness=evaluate(best, grid, (1,1), (7,7),step)#evaluate(best, grid, (1,1), (7,7))
    #print(steps_used," ", repairs," ",loops," ", dist_end," ", reached," ", fitness)
    #行为数组
    pop = init_population(step,P)
    best_ind, best_stats = eval_population(pop, grid, (1,1), (7,7))
    #print("Gen 0 best fitness =",best_stats[-1], " stats =",best_stats)
    
    # 从第0代种群里抽5次父母，看一下适应度
    for _ in range(5):
        parent = tournament_select(step,pop, grid, (1,1), (7,7), k)
        #print(evaluate(parent, grid, (1,1), (7,7), step)[-1])

    p1 = [0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,1,3]
    p2 = [3,2,1,0,3,2,1,0,3,2,1,0,3,2,1,0,3,2,2,3]
    # 一点交叉
    c1, c2 = one_point_crossover(p1, p2, pc=0.9)
    # 变异
    c1 = mutate(c1, pm)
    c2 = mutate(c2, pm)
    #print("lens:", len(c1), len(c2))
    #print("in-range check:", all(0<=x<=3 for x in c1), all(0<=x<=3 for x in c2))
    
    pop=init_population(step,P)
    for gen in range(50):  # 跑25代
        best_ind, best_stats = eval_population(pop, grid, (1,1), (7,7))
        print(f"{gen}best=",best_stats[-1],best_stats)
        pop=next_generation(pop,grid,(1,1),(7,7),step,pm,pc=0.9,elite_ratio=0.05)
        # 记录 best
        best_hist.append(best_stats[-1])
        # 记录 mean（整代平均适应度）
        fits = [evaluate(ind, grid, (1,1), (7,7), step)[-1] for ind in pop]
        mean_hist.append(sum(fits) / len(fits))
        median_hist.append(np.median(fits))
        # 记录代数
        gen_hist.append(gen)
        # 计算统计量

        best_fitness = best_stats[-1]
        best_steps   = best_stats[0]

        # 所有个体的步数，用来算平均步数
        all_stats = [evaluate(ind, grid, (1,1), (7,7), step) for ind in pop]
        steps_list = [s[0] for s in all_stats]
        fits       = [s[-1] for s in all_stats]

        mean_fitness = sum(fits) / len(fits)
        median_fitness = float(np.median(fits))
        mean_steps  = sum(steps_list) / len(steps_list)

        #写标量
         # 原来的适应度记录
        writer.add_scalar("fitness/best", best_fitness, gen)
        writer.add_scalar("fitness/mean", mean_fitness, gen)
        writer.add_scalar("fitness/median", median_fitness, gen)
        writer.add_scalars("fitness/group", {
            "best": best_fitness,
            "mean": mean_fitness,
            "median": median_fitness
        }, gen)

        # 新增：记录步数随代数的变化
        writer.add_scalar("steps/best", best_steps, gen)
        writer.add_scalar("steps/mean", mean_steps, gen)
        writer.add_scalars("steps/group", {
            "best": best_steps,
            "mean": mean_steps
        }, gen)

        # 最优序列文本维持不变
        writer.add_text("best/sequence", str(best_ind), gen)
    
    plt.figure()
    plt.plot(gen_hist, best_hist, label="Best fitness")
    plt.plot(gen_hist, mean_hist, label="Mean fitness")
    plt.plot(gen_hist, median_hist, label="Median fitness")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.title("GA Convergence")
    plt.legend()
    plt.grid(True)
    plt.show()
    # 训练结束
    writer.close()