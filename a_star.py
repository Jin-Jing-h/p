from heapq import heappush, heappop

def a_star(grid, start, goal):
    # 基本参数
    R=len(grid)
    C=len(grid[0])
    sr,sc=start
    gr,gc=goal

    # 边界处理
    if not (0<=sr<R and 0<=sc<C and 0<=gr<R and 0<=gc<C):
        return None, float('inf'), 0
    
    #是否可达
    if grid[sr][sc] == 1 or grid[gr][gc] == 1:
        return None, float('inf'), 0

    # 曼哈顿
    def h(r,c):
        return abs(r-gr) + abs(c-gc)

    # 4个方向
    dirs=[(1,0), (-1,0), (0,1), (0,-1)]

    INF=float('inf')

    g=[]
    for r in range(R):
        row=[]
        for c in range(C):
            row.append(INF)
        g.append(row)

#前驱行坐标
    parent_r=[]
    for r in range(R):
        row=[]
        for c in range(C):
            row.append(-1)
        parent_r.append(row)

#前驱列坐标
    parent_c=[]
    for r in range(R):
        row=[]
        for c in range(C):
            row.append(-1)
        parent_c.append(row)

#该位置是否为在in_open里
    in_open=[]
    for r in range(R):
        row=[]
        for c in range(C):
            row.append(False)
        in_open.append(row)

#该位置是否为已被处理
    closed=[]
    for r in range(R):
        row=[]
        for c in range(C):
            row.append(False)
        closed.append(row)

    #初始化
    g[sr][sc]=0.0
    open_list=[(sr, sc)]#待处理的候选点
    in_open[sr][sc]=True
    visited=0#遍历的点为0

    while len(open_list)>0:
        #在open_list中找f最小的结点
        best_i=0#第几个点
        br,bc=open_list[0]#取坐标
        best_f=g[br][bc]+h(br,bc)#最小路径值+h
        i=1
        while i<len(open_list):#发现更小的值就更新
            r,c=open_list[i]
            fval=g[r][c]+h(r, c)
            if fval<best_f:
                best_f=fval
                best_i=i
            i+=1

        cr,cc=open_list.pop(best_i)
        in_open[cr][cc]=False#此时不在open_list里

        if closed[cr][cc]:#已经处理好就跳过
            continue

        #命中终点：回溯路径
        if cr==gr and cc==gc:
            path=[]
            r, c=gr, gc
            while not (r==sr and c==sc):
                path.append((r, c))
                pr=parent_r[r][c]
                pc=parent_c[r][c]
                if pr==-1:  #检测是否回溯到起点
                    break
                r,c=pr,pc
            path.append((sr, sc))
            path.reverse()
            return path,g[gr][gc],visited

        #标记为已处理
        closed[cr][cc]=True
        visited+=1

        #扩展相邻格
        for dr,dc in dirs:
            nr=cr+dr
            nc=cc+dc
            #检验边界，障碍物，是否被处理过
            if nr<0 or nr>=R or nc<0 or nc>= C:
                continue
            if grid[nr][nc]==1:
                continue
            if closed[nr][nc]:
                continue
            #步长=1
            new_g=g[cr][cc]+1.0
            if new_g<g[nr][nc]:#与相邻的点相比
                g[nr][nc]=new_g
                parent_r[nr][nc]=cr
                parent_c[nr][nc]=cc
                if not in_open[nr][nc]:
                    open_list.append((nr, nc))
                    in_open[nr][nc]=True

    #无路可达
    return None, float('inf'), visited

if __name__=="__main__":
    maze = [
        # 0
        [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
        # 1
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 2
        [1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1],
        # 3
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 4  (额外竖向连通口: c=1,8,14)
        [1,0,1,1,1,1,1,1,0,1,1,1,1,1,0,1,1,1,1,1,1],
        # 5
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 6  (死胡同: c=10；蛇形连接: c=19)
        [1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,0,1],
        # 7
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 8  (竖连通: c=1,6)
        [1,0,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
        # 9
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 10 (死胡同: c=2；蛇形连接: c=19)
        [1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1],
        # 11
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 12 (竖连通: c=1,3,17)
        [1,0,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1],
        # 13
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 14 (死胡同: c=15；蛇形连接: c=19)
        [1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,0,1],
        # 15
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 16 (竖连通: c=1,12)
        [1,0,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1],
        # 17
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 18 (竖连通: c=5；蛇形连接: c=19)
        [1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1],
        # 19
        [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
        # 20
        [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    ]
    start=(1,1)
    goal=(19,19)

    path,cost,visited=a_star(maze, start, goal)
    print("路径分别为", path,cost)

    if path:
        path_set=set(path)
        for r in range(len(maze)):
            line=[]
            for c in range(len(maze[0])):
                if (r,c)==start:
                    line.append('S')
                elif (r,c)==goal:
                    line.append('G')
                elif maze[r][c]==1:
                    line.append('█')
                elif (r,c) in path_set:
                    line.append('•')
                else:
                    line.append(' ')
            print(''.join(line))
    else:
        print("无可行路径")
