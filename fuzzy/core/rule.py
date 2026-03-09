import numpy as np
#这里对传统评分矩阵进行规则生成，输入的传统评分矩阵维度为（S，Q，T）


#对分数进行归一化
def G_normalize(G,full_score):
    full_score = np.array(full_score)
    full_score_expand = full_score.reshape(1, -1, 1)
    G_norm = G / full_score_expand
    return G_norm


#基于教师历史评分波动性的区间生成方法
#将分数经过三角形隶属函数划分到九个评分区间内
def map_score_to_9_level(G,score):
        G_norm = G_normalize(G,score)
        centers = np.linspace(1,0,9)
        d = centers[0] - centers[1]
        G_expand = G_norm[...,np.newaxis]
        G_9 = np.maximum(
             0,
             1-np.abs(G_expand - centers)/d
        )
        G_9_sum = G_9.sum(axis = -1,keepdims = True)
        G_9 = G_9 / (G_9_sum + 1e-10)
        return G_9
#三角隶属函数是“连续模型”
#G_9是一个确定的隶属度矩阵，接下来要从“确定隶属度”扩展为“区间型隶属度”。


def generate_score_interval(G,score,alpha=0.6):
    """    
    参数：
    G_9 : ndarray (S, Q, T,9)
        经过归一化并且映射到九个区间的评分矩阵
    score : list
        题目分值
    alpha : float,默认1.0,后续会进行参数调整来选取较为优越的α
        区间调节系数
        
    返回：
    X_L : 区间下界
    X_U : 区间上界
    sigma_t : ndarray (T,)
        每个教师的历史评分标准差
    """
    G_9 = map_score_to_9_level(G,score)
    #G_9的维度为(S, Q, T,9)
    #sigma_t的维度为(T,9)

    sigma_t = np.std(G_9,axis = (0,1))
    sigma_expand = sigma_t.reshape(1,1,*sigma_t.shape)

    x_L = np.maximum(0 , G_9 - alpha * sigma_expand)
    x_U = np.minimum(1 , G_9 + alpha * sigma_expand)

    interval = np.stack([x_L,x_U],axis = -1)

    return interval,sigma_t


#基于评分等级邻域模糊扩散的生成方法
#先确定一个“主等级 i”，在该等级构造区间，在相邻区间i+-1构造衰减区间,最终结果只在 3 个等级上可能非零

def generate_neighbor_interval(G,score,delta = 0.6,beta = 0.6):
    """
    参数：
    G_9 : ndarray (S, Q, T,9)
        经过归一化并且映射到九个区间的评分矩阵
    delta : float,默认0.1,后续会进行参数调整来选取较为优越的δ
        邻域模糊扩散宽度，(0,1)为衰减系数
    beta : float,默认0.5,后续会进行参数调整来选取较为优越的β
        取值在(0,1),为衰减系数

    返回：
    X_L : 区间下界
    X_U : 区间上界

    """
    S,Q,T = G.shape
    G = G_normalize(G,score)
    interval = np.zeros((S,Q,T,9,2))
    level = np.round((1-G)*8).astype(int)

    for k in range(9):
        mask_main = (level == k)
        mask_left = (level == k+1)
        mask_right = (level == k-1)
        #主等级
        interval[:,:,:,k,0] = np.where(
             mask_main,
             np.maximum(0,G - delta),
             interval[:,:,:,k,0]
                                )
        interval[:,:,:,k,1] = np.where(
             mask_main,
             np.minimum(1,G + delta),
             interval[:,:,:,k,1]
        )
        #相邻等级

        interval[:,:,:,k,0] = np.where(
             mask_left | mask_right,
             np.maximum(0,G - beta * delta),
             interval[:,:,:,k,0]
        )
        interval[:,:,:,k,1] = np.where(
             mask_left | mask_right,
             np.minimum(1,G + beta * delta),
             interval[:,:,:,k,1]
        )

    return interval


import numpy as np

