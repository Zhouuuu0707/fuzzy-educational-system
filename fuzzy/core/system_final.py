from .module1_lambda import calc_lambda
from .module2_fuzzy import fuzzy_score
from .module3_transform import transform_scores, mfrm_calibration
from .module4_adjust import adjust_scores
from .module5_final import get_final
from .rule import generate_neighbor_interval
import numpy as np
from .data import *

def run_grading_system(input_data,question_scores):
    """
    系统总调度函数
    """
    
    # ==== 测试模式 ====
    if input_data is None:
        input_data = TEST_DATA
    if question_scores is None:
        question_scores = QUESTION_SCORES

    # ==== 获取输入参数已经给定的参数，并进行模型形状的转换 ====
    NUM_FEATURES = 9
    NUM_LINGUISTIC = 2


    num_students,num_questions,num_teachers =input_data.shape


    scores = np.array(input_data, dtype=np.float16).reshape((num_students,num_questions,num_teachers))#传统系统的评分

    question_scores = np.array(question_scores)

    uncertain_input = generate_neighbor_interval(scores,question_scores)
    uncertain_input = np.array(uncertain_input).reshape(
        (num_students, num_questions, num_teachers, NUM_FEATURES, NUM_LINGUISTIC)
    )


    # ==== 模块调度 ====
    lam = calc_lambda(scores)
    P_k,P,S_f = fuzzy_score(lam,uncertain_input,question_scores)
    P_norm,S_t = transform_scores(P)
    P_adj,S_a = adjust_scores(P_k,question_scores)
    final = get_final(S_t,S_a)

    final_score = np.asarray(final).tolist()
    final_score = [round(x, 2) for x in final_score]

    # ==== 输出结果 ====


    students = [
        {"学号": i + 1, "最终分数": final[i]}
        for i in range(num_students)
    ]
    # print({"students": students})
    return final_score
