from .module1_lambda import calc_lambda
from .module2_fuzzy import fuzzy_score
from .module3_transform import transform_scores, mfrm_calibration
from .module4_adjust import adjust_scores
from .module5_final import get_final
from .module_verify import *
import numpy as np
from .data import *


def run_grading_system(input_data=None):
    """
    系统总调度函数
    """
    # ==== 测试模式 ====
    if input_data is None:
        input_data = data.TEST_DATA

    # ==== 获取输入参数已经给定的参数，并进行模型形状的转换 ====
    NUM_FEATURES = 9
    NUM_LINGUISTIC = 2

    num_students = input_data["num_students"] #学生数量
    num_teachers = input_data["num_teachers"] #老师数量
    num_questions = input_data["num_questions"] #题目数量
    num_students = int(num_students)
    num_teachers = int(num_teachers)
    num_questions = int(num_questions)

    scores = input_data["student_scores"] #传统系统的评分
    uncertain_input = input_data["uncertain_input"] #不确定系统的评分
    question_scores = input_data["question_scores"] #题目分值

    scores = np.array(scores, dtype=np.float16).reshape((num_students,num_questions,num_teachers))#传统系统的评分

    uncertain_input = np.array(uncertain_input).reshape(
        (num_students, num_questions, num_teachers, NUM_FEATURES, NUM_LINGUISTIC)
    )
    question_scores = np.array(question_scores)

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

# if __name__ == "__main__":
#     run_grading_system()


def run_grading_system_mfrm(input_data=None):
    """
    系统总调度函数
    """
    # ==== 测试模式 ====
    if input_data is None:
        input_data = data.TEST_DATA

    # ==== 获取输入参数已经给定的参数，并进行模型形状的转换 ====
    NUM_FEATURES = 9
    NUM_LINGUISTIC = 2

    num_students = input_data["num_students"] #学生数量
    num_teachers = input_data["num_teachers"] #老师数量
    num_questions = input_data["num_questions"] #题目数量
    num_students = int(num_students)
    num_teachers = int(num_teachers)
    num_questions = int(num_questions)

    scores = input_data["student_scores"] #传统系统的评分
    uncertain_input = input_data["uncertain_input"] #不确定系统的评分
    question_scores = input_data["question_scores"] #题目分值

    scores = np.array(scores, dtype=np.float16).reshape((num_students,num_questions,num_teachers))#传统系统的评分

    uncertain_input = np.array(uncertain_input).reshape(
        (num_students, num_questions, num_teachers, NUM_FEATURES, NUM_LINGUISTIC)
    )
    question_scores = np.array(question_scores)

    # ==== 模块调度 ====
    lam = calc_lambda(scores)
    P_k,P,S_f = fuzzy_score(lam,uncertain_input,question_scores)
    S_t2 = mfrm_calibration(scores,P,question_scores)
    P_adj,S_a = adjust_scores(P_k,question_scores)
    final2 = get_final(S_t2,S_a)


    final_score2 = np.asarray(final2).tolist()
    final_score2 = [round(x, 2) for x in final_score2]

    # ==== 输出结果 ====


    students = [
        {"学号": i + 1, "最终分数": final2[i]}
        for i in range(num_students)
    ]
    # print({"students": students})
    return final_score2


#消融实验 去M1
def run_system_ablation_m1(input_data=None):
    """
    系统总调度函数
    """
    # ==== 测试模式 ====
    if input_data is None:
        input_data = data.TEST_DATA

    # ==== 获取输入参数已经给定的参数，并进行模型形状的转换 ====
    NUM_FEATURES = 9
    NUM_LINGUISTIC = 2

    num_students = input_data["num_students"] #学生数量
    num_teachers = input_data["num_teachers"] #老师数量
    num_questions = input_data["num_questions"] #题目数量
    num_students = int(num_students)
    num_teachers = int(num_teachers)
    num_questions = int(num_questions)

    scores = input_data["student_scores"] #传统系统的评分
    uncertain_input = input_data["uncertain_input"] #不确定系统的评分
    question_scores = input_data["question_scores"] #题目分值

    scores = np.array(scores, dtype=np.float16).reshape((num_students,num_questions,num_teachers))#传统系统的评分

    uncertain_input = np.array(uncertain_input).reshape(
        (num_students, num_questions, num_teachers, NUM_FEATURES, NUM_LINGUISTIC)
    )
    question_scores = np.array(question_scores)

    # ==== 模块调度 ====
    lam = np.full_like(calc_lambda(scores), 0.5)
    P_k,P,S_f = fuzzy_score(lam,uncertain_input,question_scores)
    P_norm,S_t = transform_scores(P)
    P_adj,S_a = adjust_scores(P_k,question_scores)
    final = get_final(S_t,S_a)

    final_score = np.asarray(final).tolist()
    final_score = [round(x, 2) for x in final_score]

    return final_score


# 消融实验 去模块3
def run_system_ablation_m3(input_data=None):
    """
    系统总调度函数
    """
    # ==== 测试模式 ====
    if input_data is None:
        input_data = data.TEST_DATA

    # ==== 获取输入参数已经给定的参数，并进行模型形状的转换 ====
    NUM_FEATURES = 9
    NUM_LINGUISTIC = 2

    num_students = input_data["num_students"] #学生数量
    num_teachers = input_data["num_teachers"] #老师数量
    num_questions = input_data["num_questions"] #题目数量
    num_students = int(num_students)
    num_teachers = int(num_teachers)
    num_questions = int(num_questions)

    scores = input_data["student_scores"] #传统系统的评分
    uncertain_input = input_data["uncertain_input"] #不确定系统的评分
    question_scores = input_data["question_scores"] #题目分值

    scores = np.array(scores, dtype=np.float16).reshape((num_students,num_questions,num_teachers))#传统系统的评分

    uncertain_input = np.array(uncertain_input).reshape(
        (num_students, num_questions, num_teachers, NUM_FEATURES, NUM_LINGUISTIC)
    )
    question_scores = np.array(question_scores)

    # ==== 模块调度 ====
    lam = calc_lambda(scores)
    P_k,P,S_f = fuzzy_score(lam,uncertain_input,question_scores)
    P_k = np.array(P_k)
    print("type(P_k)",type(P_k))
    print(P_k.shape)
    icc = compute_icc(P_k)
    print("icc:",icc)
    ks_matrix, p_matrix = compute_teacher_ks(P_k)
    ks_mean = mean_ks_stat(ks_matrix)
    print("KS均值",ks_mean)
    # P_norm,S_t = transform_scores(P)
    P_adj,S_a = adjust_scores(P_k,question_scores)
    final = get_final(S_f,S_a)

    final_score = np.asarray(final).tolist()
    final_score = [round(x, 2) for x in final_score]

    return final_score

def run_system_ablation_m5(input_data=None):
    """
    系统总调度函数
    """
    # ==== 测试模式 ====
    if input_data is None:
        input_data = data.TEST_DATA

    # ==== 获取输入参数已经给定的参数，并进行模型形状的转换 ====
    NUM_FEATURES = 9
    NUM_LINGUISTIC = 2

    num_students = input_data["num_students"] #学生数量
    num_teachers = input_data["num_teachers"] #老师数量
    num_questions = input_data["num_questions"] #题目数量
    num_students = int(num_students)
    num_teachers = int(num_teachers)
    num_questions = int(num_questions)

    scores = input_data["student_scores"] #传统系统的评分
    uncertain_input = input_data["uncertain_input"] #不确定系统的评分
    question_scores = input_data["question_scores"] #题目分值

    scores = np.array(scores, dtype=np.float16).reshape((num_students,num_questions,num_teachers))#传统系统的评分

    uncertain_input = np.array(uncertain_input).reshape(
        (num_students, num_questions, num_teachers, NUM_FEATURES, NUM_LINGUISTIC)
    )
    question_scores = np.array(question_scores)

    lam = calc_lambda(scores)
    P_k,P,S_f = fuzzy_score(lam,uncertain_input,question_scores)
    P_norm,S_t = transform_scores(P)
    P_adj,S_a = adjust_scores(P_k,question_scores)
    final = (S_f + S_a)/2

    final_score = np.asarray(final).tolist()
    final_score = [round(x, 2) for x in final_score]

    return final_score