import numpy as np
from .module4_adjust import _fuzzify
# 行 = transformed mark 等级，列 = adjusted mark 等级
# 0=low, 1=ml, 2=me, 3=mh, 4=hi
rule25 = np.array([
    [0, 1, 2, 2, 3],   # low
    [1, 1, 2, 3, 3],   # ml
    [2, 2, 2, 3, 4],   # me
    [2, 3, 3, 3, 4],   # mh
    [3, 3, 4, 4, 4]    # hi
])



def _mamdani_fuse(t_mark, a_mark):
    """
    输入:t_mark  transformed mark (0-100)
          a_mark  adjusted mark  (0-100)
    输出：最终 0-100 分
    """
    # 1. 模糊化（归一到 0-1）
    t_mu = _fuzzify(t_mark / 100.0)
    a_mu = _fuzzify(a_mark / 100.0)

    # 2. 激活强度（Mamdani：取小）
    act = np.minimum.outer(t_mu, a_mu)   # 5×5

    # 3. 规则映射 → 输出等级
    out_mu = np.zeros(5)
    for wt in range(5):
        for wa in range(5):
            out_level = rule25[wt, wa]
            out_mu[out_level] = max(out_mu[out_level], act[wt, wa])

    # 4. 重心法反模糊
    core = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    final01 = (out_mu * core).sum() / (out_mu.sum() + 1e-12)
    return final01 * 100.0

def get_final(S_T, S_A):
    """
    S_T : (S,)  Module-3 transformed mark
    S_A : (S,)  Module-4 adjusted mark
    return : (S,) 最终卷面分
    """
    return np.array([_mamdani_fuse(t, a) for t, a in zip(S_T, S_A)])

full_score=1

# def _mamdani_fuse(S_T, S_A,p):
#     """
#     输入:进行教师宽严校准后的总分向量S_T，其维度为(S,)
#          答卷四因子调整后的总分向量S_A，其维度为(S,)
#     输出：最终评分结果final,其维度为(S,)
#         其中rule为模糊推理表的矩阵化表示，其维度为(5,5)
#     """
#     步骤一：将总分向量归一化到(0,1)区间
#     full_score = p.sum()
#     t = _fuzzify(S_T / full_score)
#     a = _fuzzify(S_A / full_score)
#     步骤二：计算激活强度
#     act = np.minimum.outer(t, a) 
#     for wt in range(5):
#         for wa in range(5):
#             out_level = rule[wt, wa]
#             out_mu[out_level] = max(out_mu[out_level], act[wt, wa])
#     步骤三：反模糊化
#     core = [0.1, 0.3, 0.5, 0.7, 0.9]
#     final = (out_mu * core).sum() / out_mu.sum() 
#     final = final * full_score 
#     return final