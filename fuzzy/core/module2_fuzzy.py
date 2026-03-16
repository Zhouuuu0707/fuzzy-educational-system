import numpy as np


grade_LU = np.array([[0.91,1],[0.81,0.9],[0.71,0.8],[0.61,0.7],
                     [0.51,0.6],[0.41,0.5],[0.25,0.4],[0.1,0.24],[0,0.09]])
#(9,2)
def compress(interval, lam):
    a, b = interval
    return (1-lam)*a + lam*b

#lambda的维度是(Q,T)
#input的维度是(S,Q,T,9,2)
#输入的qi是每题的分值，其维度为[Q]
def fuzzy_score(lambdas,input,qi):
    S, Q, T, _, _ = input.shape
#E_k的维度是(T,Q,9)，是一个标准
#还要针对九个等级来增加一个新的维度，引入学生维度，E_hk维度是(S,Q,T,9)
#D_k是教师j对答题卡h上问题i的满意度的模糊值，所以他的维度是(S,T,Q)
#P_k是教师j对答题卡h上问题i的分值的模糊值，所以他的维度是(S,T,Q)
#P是教师j对答题卡h的满意度，所以要对P_k求一个和，即求答卷的总分
    E_k = (1-lambdas)[...,None]*grade_LU[:,0]+lambdas[...,None]*grade_LU[:,1]
    E_hk = (1-lambdas)[None,...,None]*input[...,0] + lambdas[None,...,None]*input[...,1]
#这里运用了矩阵的广播，避免使用循环，提高运算速度

    D_k = np.einsum('...j,...j->...', E_k, E_hk)/(E_hk.sum(axis=-1)+ 1e-12)
    
#此处的einsum函数表示对最后的维度，即Q来进行一个压缩，相乘之后再求和，保留最后一维之前的所有公共维度
    qi = np.array(qi)
    P_k = D_k * qi[None,:,None]
    P = np.sum(P_k,axis=1)
    S_f = P.mean(axis=1)

    return P_k, P,S_f