import numpy as np
#---------- Module 4 : 答卷质量四因子调整 ----------

def _fuzzify(x,low=0.0,high=1.0):
    """
    把 0-1 的 crisp 值映射到 5 个模糊集合
    返回行向量 [lw, ml, me, mh, hi]
    """
    core = np.array([0.1,0.3,0.5,0.7,0.9])
    M = np.zeros(5)
    for i in range(5):
        if i == 0 and x <= core[0]:
            M[i] = 1.0
        elif i == 4 and x >= core[4]:
            M[i] = 1.0
        elif core[i-1] <= x <= core[i]:
            M[i-1] = (core[i] - x) / (core[i] - core[i-1])
            M[i]   = (x - core[i-1]) / (core[i] - core[i-1])
        elif core[i] <= x <= core[i+1]:
            M[i]   = (core[i+1] - x) / (core[i+1] - core[i])
            M[i+1] = (x - core[i]) / (core[i+1] - core[i])
    return M / (M.sum() + 1e-12)

def _defuzzify(M):
    """重心法反模糊化"""
    core = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    return (M * core).sum() / (M.sum() + 1e-12)


def adjust_scores(P_k, qi):
    """
    输入P_k : ndarray, shape=(S,Q,T)
        Module-2 输出的“每题模糊分”
    qi  : length=Q,原始卷面各题满分
    返回
    P_adj : ndarray, shape=(S,T)
        调整后的卷面总分
    S_A   : 1-D array, length=S
        再按教师平均后的最终 adjusted mark
    """
    S,Q,T = P_k.shape
#step1 and step2 :求每个问题在没份答题卡上的评分矩阵M，并根据评分矩阵M找到最高和最低的20%的数据
#然后由关系式求出问题的难度d和问题的区分度f，再由fuzzify函数求出难度和区分度的隶属度

    # ---- 在S维度上求均值得到M矩阵 ----
    M= P_k.mean(axis=2)
    # M的维度应该是（S,Q）
    # ---- 难度 d_i 和 区分度 f_i ----
    # 高低分组各取 20%
    d = np.zeros(Q)
    f = np.zeros(Q)
    D_m =[]
    F_m = []
    for i in range(Q):
        score_i = M[:, i]
        cut = int(np.ceil(0.2 * S))
        #cut是指取多少个数据
        high = np.partition(score_i, -cut)[-cut:].mean()
        low  = np.partition(score_i,  cut)[:cut].mean()
        d[i] = 1.0 - (high + low) / (2 * qi[i])
        f[i] = (high - low) / qi[i]
        D_m.append(_fuzzify(d[i]))
        F_m.append(_fuzzify(f[i]))
        # 权重中的D、F矩阵，得到一个隶属度,其值表示难度等级wd和辨别等级wf，以此来求答案成本等级w

#step3：列出模糊推理规则rule，执行模糊推理以评估每个问题的答案成本ai
    #规则表：行=区分度，列=难度，5×5 表格（见论文 Table-4），是人为给定的
    # ---- 模糊规则合成“答题代价”a_i ----
    
    rule = np.array([
        [1, 1, 2, 2, 3],   # LW
        [1, 2, 2, 3, 4],   # ML
        [2, 2, 3, 4, 4],   # ME
        [2, 3, 4, 4, 5],   # MH
        [3, 4, 4, 5, 5]    # HI
    ]) - 1   
    

    a = np.zeros(Q)
#step4：根据d和f以及给出的表达式求出权重
    A_m = np.zeros((Q, 5))
    for i in range(Q):
        sum_df = (np.abs(d - d[i]).sum() + np.abs(f - f[i]).sum())
        theta_d = 0.5 * (0.5 + np.abs(d[i] - d).sum() / (sum_df + 1e-12))
        theta_f = 1.0 - theta_d
#step5：根据权重求出每个问题的答案成本等级a
        # 网格激活强度 (5,5)
        act = theta_d * D_m[i].reshape(-1,1) + theta_f * F_m[i].reshape(1,-1)

        # 按规则表取最大
        for wd in range(5):
            for wf in range(5):
                w = rule[wd, wf]      # 0…4
                A_m[i, w] = max(A_m[i, w], act[wd, wf])

        # 反模糊化得 crisp a[i]
        a[i] = _defuzzify(A_m[i])

#step6:问题权重c_i，同一题目在不同答题卡上的得分差异较大时，该题在评分体系中的权重就越高
    c = np.zeros(Q)
    C_m = []
    for i in range(Q):
        diff = 0.0
        for h in range(S):
            for t in range(S):
                diff += abs(M[h, i] - M[t, i])
        c[i] = 0.5 * (1.0 / Q + diff / (diff.sum() + 1e-12))
        C_m.append(_fuzzify(c[i]))
    # 归一化到 [0,1]
    c /= (c.sum() + 1e-12)

#step8 and 9：计算答案成本的权重θa和答案权重的权重θc，并基于a_i和c_i来模糊合成“调整系数”e_i ----
    #其中a_i和c_i的维度均为（5，）

    e = np.zeros(Q)
    E_m = np.zeros((Q, 5))
    for i in range(Q):
        sum_ac = (np.abs(a[:, None] - a).sum() + np.abs(c[:, None] - c).sum())
        theta_a = 0.5 * (0.5 + np.abs(a[i] - a).sum() / (sum_ac + 1e-12))
        theta_c = 1.0 - theta_a
        act2 = theta_a * A_m[i].reshape(-1,1) + theta_c * C_m[i].reshape(1,-1)


        for wa in range(5):
            for wc in range(5):
                w = rule[wa, wc]   # 同一张规则表复用
                E_m[i,w] = max(E_m[i,w], act2[wa, wc])
        e[i] = _defuzzify(E_m)


#step10：调整后的题目分值 q̃_i 并重新缩放
    q_tilde = qi * (1.0 + e)
    scale = 100.0 / q_tilde.sum()
    q_final = q_tilde * scale  #保证总分仍是100

    # ---- 8. 把学生原得分映射到新分值 ----
    # 先让每题得分按新权重重新缩放
    M_new = M * (q_final / qi)[None, :]
    P_adj = M_new.sum(axis=1)[:, None]  # (S,1)
    # 再按教师维展开，保持与 Module-3 接口一致
    P_adj = np.broadcast_to(P_adj, (S, T))
    S_A = P_adj.mean(axis=1)

    return P_adj, S_A



