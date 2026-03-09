#模块一：计算教师对每道题的“乐观指数”，用传统的方法来计算
#输入的是一个三维列表，代表传统教师的评分[SxQxT]，其中S代表学生人数，Q代表题目数量，T代表教师人数
#现在需要计算教师对每个题目的乐观指数，就要看每张答题卡处该题的评分，以此来计算一个平均值
#输出是一个二维列表，代表每个教师对每道题目的乐观指数
import numpy as np

#二维模块

def calc_lambda(scores):   
    lambda_ = np.zeros(scores.shape[1:])
    meanM  = np.zeros(scores.shape[1:])

    for i in range(scores.shape[1]):
        for j in range(scores.shape[2]):
            mean = scores[:,i,j].mean()
            meanM[i][j] = mean
            
    for i in range(meanM.shape[0]):
        for j in range(meanM.shape[1]):
            min = meanM[i,:].min()
            max = meanM[i,:].max()
            if min == max:
                lambda_[i][j] = 1
            else:
                lambda_[i][j] = (meanM[i][j] - min) / (max - min)
    return lambda_

