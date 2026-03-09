import numpy as np
from module4_adjust import _fuzzify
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

