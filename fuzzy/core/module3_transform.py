from module_verify import *

import numpy as np

#计算维度为2的矩阵的icc值
def icc_2_1(X):
    """
    输入:
        X: numpy array, shape (S, T)
           S = 学生数
           T = 教师数
    返回:
        ICC值
    """
    X = np.asarray(X, dtype=np.float64)
    S, T = X.shape

    # 均值
    mean_total = np.mean(X)
    mean_row = np.mean(X, axis=1, keepdims=True)
    mean_col = np.mean(X, axis=0, keepdims=True)

    # 总平方和
    SST = np.sum((X - mean_total) ** 2)

    # 行平方和（学生）
    SSR = T * np.sum((mean_row - mean_total) ** 2)

    # 列平方和（教师）
    SSC = S * np.sum((mean_col - mean_total) ** 2)

    # 误差平方和
    SSE = SST - SSR - SSC

    MSR = SSR / (S - 1)
    MSC = SSC / (T - 1)
    MSE = SSE / ((S - 1) * (T - 1))

    # ICC(2,1)
    icc = (MSR - MSE) / (MSR + (T - 1) * MSE + T * (MSC - MSE) / S)

    return icc


#计算维度为2的矩阵的ks值
def compute_teacher_ks_2(G):
    """
    G: (S,T)
    返回：
        ks_matrix  : KS统计量矩阵 (T,T)
        p_matrix   : p值矩阵 (T,T)
    """
    T = G.shape[-1]
    
    ks_matrix = np.zeros((T, T))
    p_matrix = np.zeros((T, T))
    
    for i in range(T):
        for j in range(i+1, T):
            
            # 展平成一维（把所有学生和题目合并）
            score_i = G[:,i].flatten()
            score_j = G[:,j].flatten()
            #双样本KS检验，检验两组样本是否来自同一分布，比较两组样本的累积分布函数
            #其中返回stat为D值，越接近0表示越相似，即差异越小；p_value用于假设检验
            stat, p_value = ks_2samp(score_i, score_j)
            
            ks_matrix[i, j] = stat
            ks_matrix[j, i] = stat
            
            p_matrix[i, j] = p_value
            p_matrix[j, i] = p_value
    
    return ks_matrix, p_matrix

import numpy as np
# import matplotlib.pyplot as plt

# def visualize_lagrange_mapping(p_raw, coef, title="Lagrange Mapping"):
#     """
#     p_raw: 原始评分（如 pS 或 pL）
#     coef: [a, b, c] 插值系数
#     """

#     a, b, c = coef

#     # 连续区间
#     x = np.linspace(min(p_raw) - 1, max(p_raw) + 1, 200)
#     y = a * x**2 + b * x + c

#     # 映射点
#     y_map = a * p_raw**2 + b * p_raw + c

#     plt.figure(figsize=(6, 4))
#     plt.plot(x, y, label="拉格朗日插值曲线")
#     plt.scatter(p_raw, y_map, color='red', zorder=3, label="Mapped Scores")
#     plt.scatter(p_raw, p_raw, color='gray', alpha=0.4, label="Original Scores")

#     plt.xlabel("原始数据")
#     plt.ylabel("一般化数据")
#     plt.title(title)
#     plt.legend()
#     plt.grid(True)
#     plt.show()

def lagrange_3_point(Δ: float):
    x = np.array([0, 100, 50+Δ])
    y = np.array([0, 100, 50])
    
    coef = np.polyfit(x, y, 2)
    return coef


#模块一：计算教师对每道题的“乐观指数”，用传统的方法来计算
#输入的是一个三维列表，代表传统教师的评分[SxQxT]，其中S代表学生人数，Q代表题目数量，T代表教师人数
#现在需要计算教师对每个题目的乐观指数，就要看每张答题卡处该题的评分，以此来计算一个平均值
#输出是一个二维列表，代表每个教师对每道题目的乐观指数
#lambda的维度是(Q,T)

#拉格朗日插值法来划分教师类型
def transform_scores(P):
    S,T = P.shape
#step1：计算每个教师对每个学生的乐观指数，并以此给教师分类
    p_min = P.min(axis=1,keepdims=True)
    p_max = P.max(axis=1,keepdims=True)
    range_ptp = np.where(p_max > p_min, p_max - p_min, 1.0)
    mu = np.where(P == p_max, 1.0, (P - p_min) / range_ptp)
#根据mu的阈值将教师分为三类，分为三类：0为严格，1为中，2为宽容
    type_mask = np.zeros((S,T),dtype=np.int8)
    type_mask[mu<1/3] = 0
    type_mask[(mu>=1/3) & (mu<2/3)] = 1
    type_mask[mu>=2/3] = 2
#step2：计算三中类型老师的平均分数
    one_hot = np.eye(3,dtype=np.float32)[type_mask]
    class_sum = np.einsum('st,stk->sk',P,one_hot)
    class_cnt = one_hot.sum(axis=1)
    #在这里进行了安全除法，防止除数为0
    class_avg = np.divide(class_sum,class_cnt,
                          out=np.zeros_like(class_sum),
                          where=class_cnt!=0)
    pS,pN,pL = class_avg[:,0],class_avg[:,1],class_avg[:,2]

    for i, (p, name) in enumerate([(pS, '严格'), (pN, '正常'), (pL, '宽松')]):
            mask_invalid = (class_cnt[:, i] == 0) | np.isnan(p) | np.isinf(p)
            if mask_invalid.any():
                # 用其他两类的平均填充
                other_idx = [j for j in range(3) if j != i]
                other_avg = (class_avg[:, other_idx[0]] + class_avg[:, other_idx[1]]) / 2
                p[mask_invalid] = other_avg[mask_invalid]
        
#step3:拉格朗日插值来将模式转换为正常模式，找与正常关系之间的关系式
    # 严格→正常
    ΔS = pS-pN
    coef_S = np.array([lagrange_3_point(Δ) for Δ in ΔS])
    p_norm_S = coef_S[:,0]*pS**2 + coef_S[:,1]*pS + coef_S[:,2]
    # 宽松→正常
    ΔL = pL-pN
    coef_L = np.array([lagrange_3_point(Δ) for Δ in ΔL])
    p_norm_L = coef_L[:,0]*pL**2 + coef_L[:,1]*pL + coef_L[:,2]
    # 正常保持不变
    p_norm_N = pN
    p_norm_class = np.stack([p_norm_S,p_norm_N,p_norm_L],axis=1)
    p_norm = np.einsum('stk,sk->st',one_hot,p_norm_class)

    print("icc值",icc_2_1(p_norm))

    S_T = p_norm.mean(axis=1)
    # 选一个学生 i
    #i = 0

    # 严格教师
    # visualize_lagrange_mapping(
    #     p_raw=np.array([pS[i]]),
    #     coef=coef_S[i],
    #     title="Strict → Normal Score Mapping"
    # )

    # # 宽松教师
    # visualize_lagrange_mapping(
    #     p_raw=np.array([pL[i]]),
    #     coef=coef_L[i],
    #     title="Lenient → Normal Score Mapping"
    # )
    
    ks_matrix, p_matrix = compute_teacher_ks_2(p_norm)
    ks_mean = mean_ks_stat(ks_matrix)
    print("KS均值",ks_mean)

    return p_norm,S_T


#MFRM
import numpy as np

def estimate_teacher_severity(G):
    """
    简化版 Many-Facet Rasch 教师严厉度估计
    
    参数：
    G : ndarray (S, T)
        原始评分矩阵
    
    返回：
    b_k : ndarray (T,)
        教师严厉度参数
    """
    # 每个教师的平均评分
    teacher_mean = np.mean(G, axis=0)  # (T,)
    global_mean = np.mean(G)    
    b_k = np.log(teacher_mean / global_mean)
    
    return b_k


#    使用教师严厉度参数进行评分校准
def mfrm_calibration(G, P,score):
    """    
    参数：
    G : 原始评分矩阵 (S, Q, T) 
    P : 教师乐观指数矩阵 (S, T)
    score :每题满分  (Q,)
    
    返回：
    G_corrected : 校准后的评分矩阵 (S, Q, T)
    b_k : 教师严厉度参数 (T,)
    """
    
    S, Q, T = G.shape
    G_corrected = np.zeros_like(G)
    
    # 估计教师严厉度
    b_k = estimate_teacher_severity(P)
    
    for k in range(T):
        G_corrected[:, :, k] = G[:, :, k] / np.exp(b_k[k])    
    # 防止越界
    for q in range(Q):
        G_corrected[:, q, :] = np.clip(G_corrected[:, q, :], 0, score[q])

    print("MFRM的icc值",compute_icc(G_corrected))
    S_T = G_corrected.sum(axis=1).mean(axis=1)
    ks_matrix, p_matrix = compute_teacher_ks(G_corrected)
    ks_mean = mean_ks_stat(ks_matrix)
    print("KS均值",ks_mean)
    return S_T