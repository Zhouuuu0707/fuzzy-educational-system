import numpy as np
from scipy.stats import rankdata
from scipy.stats import ks_2samp

def generate_score(
        S=10,
        Q=5,
        T=8,
        full_score=None,        # 每题满分数组 (Q,)
        ability_std=0.1,        # 学生能力波动,比例波动
        teacher_bias_std=0.1,   # 教师偏差波动
        teacher_noise_std=0.1,  # 教师随机误差
        difficulty_std=0.1,     # 题目难度
        seed=None
):
    """
    生成评分矩阵 G (S,Q,T)
    每题分值不同
    """

    if seed is not None:
        np.random.seed(seed)

    if full_score is None:
        full_score = np.ones(Q) * 20
    
    theta = np.random.normal(0.7, ability_std, S)

    #教师偏差
    teacher_bias = np.random.normal(0, teacher_bias_std, T)

    #题目难度
    difficulty = np.random.normal(0, difficulty_std, Q)

    G = np.zeros((S, Q, T))

    for i in range(S):
        for q in range(Q):
            for t in range(T):

                noise = np.random.normal(0, teacher_noise_std)

                # 比例得分
                ratio = (
                    theta[i]
                    + teacher_bias[t]
                    - difficulty[q]
                    + noise
                )

                # 限制在0~1
                ratio = np.clip(ratio, 0, 1)

                # 转换为该题实际分值
                G[i, q, t] = ratio * full_score[q]
                
    G = np.round(G*2)/2                

    return G


#ICC指标,(S,Q,T)维度

def compute_icc(G):
    """
    G: (S,Q,T)
    返回:
        ICC
    """
    
    Y = G.mean(axis=1)  # (S,T)
    n,k = Y.shape
    
    grand_mean = Y.mean()
 
    mean_student = Y.mean(axis=1)
    mean_teacher = Y.mean(axis=0)
    
    SS_student = k * np.sum((mean_student - grand_mean)**2)
    SS_teacher = n * np.sum((mean_teacher - grand_mean)**2)
    SS_total = np.sum((Y - grand_mean)**2)
    SS_error = SS_total - SS_student - SS_teacher
    

    MS_student = SS_student / (n - 1)
    MS_error = SS_error / ((n - 1)*(k - 1))
    
    ICC = (MS_student - MS_error) / (MS_student + (k - 1)*MS_error)
    
    return ICC



#MSE函数
def compute_mse(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.mean((a - b)**2)


#排名翻转率
def compute_rank_flip_rate(a, b):
    """
    输入：
    a: 原始学生总分
    b: 扰动后学生总分

    输出： 排名翻转率
    """
    a = np.array(a)
    b = np.array(b)
    rank_a = rankdata(-a)  # 分数高排名靠前
    rank_b = rankdata(-b)
    
    S = len(a)
    #所有的学生两两比较，可以产生的比较次数
    total_pairs = S * (S - 1) // 2
    flip = 0
    #排名发生了变化，则乘积为负数，flip加1
    for i in range(S):
        for j in range(i+1, S):
            if (rank_a[i] - rank_a[j]) * (rank_b[i] - rank_b[j]) < 0:
                flip += 1
    
    return flip / total_pairs



#教师子集搅动实验
def teacher_subset_stability(input_data,score_func, n_repeat=50):    
    """
    data: 输入数据集合
    rule_func:不确定评分的生成函数，在rule模块中定义
    score_func: 评分函数,系统评分方法，输入G,输出(S,)
    n_repeat:实验重复次数，默认为50
    """
    
    uncertain_input = input_data["uncertain_input"]
    G = input_data["student_scores"]
    S, Q, T = G.shape
    
    # 原始结果
    base_score = score_func(input_data)
    print("原始结果:",base_score)
    
    mse_list = []
    flip_list = []
    input_data.update({"num_teachers":T-1,})
    
    for i in range(n_repeat): 
        # 随机删除一个教师
        t_remove = np.random.randint(T)
        G_sub = np.delete(G, t_remove, axis=2)
        un_sub = np.delete(uncertain_input, t_remove, axis=2)
        input_data.update({"uncertain_input":un_sub,"student_scores":G_sub})    

        # 重新计算分数

        new_score = score_func(input_data)
        # 计算稳定性指标
        mse = compute_mse(base_score, new_score)
        flip = compute_rank_flip_rate(base_score, new_score)
        
        mse_list.append(mse)
        flip_list.append(flip)
    
    return np.mean(mse_list), np.mean(flip_list)

# KS指标公平性
def compute_teacher_ks(G):
    """
    G: (S,Q,T)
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
            score_i = G[:,:,i].flatten()
            score_j = G[:,:,j].flatten()
            #双样本KS检验，检验两组样本是否来自同一分布，比较两组样本的累积分布函数
            #其中返回stat为D值，越接近0表示越相似，即差异越小；p_value用于假设检验
            stat, p_value = ks_2samp(score_i, score_j)
            
            ks_matrix[i, j] = stat
            ks_matrix[j, i] = stat
            
            p_matrix[i, j] = p_value
            p_matrix[j, i] = p_value
    
    return ks_matrix, p_matrix

#计算平均KS值
def mean_ks_stat(ks_matrix):
    """
    ks_matrix: KS统计量矩阵 (T,T)
    返回：
        mean_ks: 
    """
    T = ks_matrix.shape[0]
    total = 0
    count = 0
    for i in range(T):
        for j in range(i+1, T):
            total += ks_matrix[i, j]
            count += 1
    return total / count

#计算MAE值
def comupte_mae(a, b):
    """
    计算 MAE (Mean Absolute Error) 平均绝对误差
    
    参数:
        y_true: 真实值数组
        y_pred: 预测值数组
    
    返回:
        mae: 平均绝对误差
    """
    a = np.array(a)
    b = np.array(b)
    return np.mean(np.abs(a - b))
