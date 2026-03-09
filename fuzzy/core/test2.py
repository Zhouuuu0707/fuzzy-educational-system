from grading_system import *
import numpy as np
from rule import *
from module_verify import *
from scipy.stats import spearmanr

full_score = [10,15,20,25,30]
ns = 10
nt = 10
nq = 5
g = generate_score(S=ns, Q=nq, T=nt, seed=32,full_score=full_score)
g = np.array(g).reshape(ns,nq,nt)

# print(g)

# # print("**********对原始评分单纯求均值**********")
out_score_mean = np.sum(g,axis=1).mean(axis=1)

# print("对原始评分单纯求均值结果为：",out_score_mean)
result1,s = generate_score_interval(g, full_score)
result2 = generate_neighbor_interval(g,full_score)
icc = compute_icc(g)
print('原始矩阵的icc',icc)
print("**********KS检验**********")
ks_matrix, p_matrix = compute_teacher_ks(g)
ks_mean = mean_ks_stat(ks_matrix)
print("KS均值",ks_mean)


input_data1 = {
        "num_students":ns,
        "num_teachers":nt,
        "num_questions":nq,
        "student_scores":g,
        "uncertain_input":result1,
        "question_scores":full_score
    }

input_data2 = {
        "num_students":ns,
        "num_teachers":nt,
        "num_questions":nq,
        "student_scores":g,
        "uncertain_input":result2,
        "question_scores":full_score
    }
print("\n")
out_score_standard = run_grading_system(input_data2)

print("**********消融实验 M1**********")
out_score_m1 = run_system_ablation_m1(input_data2)
print("消融实验M1的结果：",out_score_m1)
mse_m1_2 = compute_mse(out_score_standard,out_score_m1)
print("消融实验M1和标准系统函数的mse值：",mse_m1_2)
rho= compute_rank_flip_rate(out_score_standard, out_score_m1)
print("消融实验M1和标准系统函数的spearmanr值：",rho)
print("\n")



print("**********消融实验 M3**********")
out_score_m3 = run_system_ablation_m3(input_data2)
print("消融实验M3的结果：",out_score_m1)
mse_m3 = compute_mse(out_score_standard,out_score_m3)
print("消融实验M1和标准系统函数的mse值：",mse_m3)
rho= compute_rank_flip_rate(out_score_standard, out_score_m3)
print("消融实验M1和标准系统函数的spearmanr值：",rho)
print("\n")

print("**********消融实验 M5**********")
out_score_m5 = run_system_ablation_m5(input_data2)
print("消融实验M5的结果：",out_score_m5)
mse_m5 = compute_mse(out_score_standard,out_score_m5)
print("消融实验M5和标准系统函数的mse值：",mse_m5)
rho = compute_rank_flip_rate(out_score_standard, out_score_m5)
print("消融实验M1和标准系统函数的spearmanr值：",rho)
print("\n")

# print("**********拉格朗日插值**********")
# # out_score_1 = run_grading_system(input_data1)
# out_score_2 = run_grading_system(input_data2)
# print("out_score_2",out_score_2)
# print("\n")
# print("**********MFRM**********")
# out_score_mfrm = run_grading_system_mfrm(input_data2)
# print("out_score_mfrm",out_score_mfrm)
# mse_teacher_transform = compute_mse(out_score_2,out_score_mfrm)
# print("mse_teacher_transform:",mse_teacher_transform)

# mse_r1 = compute_mse(out_score_mean,out_score_mfrm)
# mse_r2 = compute_mse(out_score_mean,out_score_2)
# print("mse_r1",mse_r1)
# print("mse_r2",mse_r2)

# print("**********教师历史评分波动性实验**********")
# mse_sc , flip_sc = teacher_subset_stability(input_data1,run_grading_system,n_repeat=nt)
# print('mse:',mse_sc)
# print('flip:',flip_sc)

# print("**********评分等级邻域模糊扩散实验**********")
# mse_nei , flip_nei = teacher_subset_stability(input_data2, run_grading_system,n_repeat=nt)
# print('mse:',mse_nei)
# print('flip:',flip_nei)



# #参数敏感度实验
# alpha_list = [0.2,0.4,0.6,0.8,1.0]

# alpha_mse = []
# alpha_rfr = []
# for gamma in alpha_list:
#     result_gamma,sigma = generate_score_interval(g, full_score, alpha=gamma)
#     input_data_alpha = {
#         "num_students":ns,
#         "num_teachers":nt,
#         "num_questions":nq,
#         "student_scores":g,
#         "uncertain_input":result_gamma,
#         "question_scores":full_score
#     }
#     out_score_alpha = run_grading_system(input_data_alpha)
#     mse_alpha = compute_mse(out_score_mean,out_score_alpha)
#     rfr = compute_rank_flip_rate(out_score_mean,out_score_alpha)
#     alpha_mse.append(mse_alpha)
#     alpha_rfr.append(rfr)
#     # print("当前alpha为：",gamma,"，mse为：",mse_alpha,"，rfr为：",rfr)
# print(alpha_mse,alpha_rfr)


# import matplotlib.pyplot as plt
# import matplotlib

# matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
# matplotlib.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# plt.figure()
# plt.plot(alpha_list, alpha_mse, color = "#ff7f0e" , marker='o', label="MSE")
# plt.ylim(4,13)
# plt.xlabel("α")
# plt.ylabel("数值")
# plt.title("参数敏感性实验")
# plt.legend()
# plt.grid(True)
# ax = plt.gca()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# plt.show()

# delta_list = [0.2,0.4,0.6,0.8]
# beta_list = [0.2,0.4,0.6,0.8]


# fun2_mse = []
# func2_rfr = []
# for delta in delta_list:
#     for beta in beta_list:    
#         result_gamma = generate_neighbor_interval(g, full_score, delta=delta, beta=beta)
#         input_data = {
#             "num_students":ns,
#             "num_teachers":nt,
#             "num_questions":nq,
#             "student_scores":g,
#             "uncertain_input":result_gamma,
#             "question_scores":full_score
#         }
#         out_score_gamma = run_grading_system(input_data)
#         mse_gamma = compute_mse(out_score_mean,out_score_gamma)
#         rfr = compute_rank_flip_rate(out_score_mean,out_score_gamma)
#         fun2_mse.append(mse_gamma)
#         func2_rfr.append(rfr)
#         # print("当前alpha为：",gamma,"，mse为：",mse_alpha,"，rfr为：",rfr)
# print(np.array(fun2_mse),np.array(func2_rfr))


# import matplotlib.pyplot as plt
# import matplotlib

# matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
# matplotlib.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
# mse_1 = fun2_mse[0:4]
# mse_2 = fun2_mse[4:8]
# mse_3 = fun2_mse[8:12]
# mse_4 = fun2_mse[12:16]


# plt.figure(figsize=(4,3), dpi=300)

# plt.plot(beta_list, mse_1,color='#4C72B0', linewidth=1.5, label='δ=0.2')
# plt.plot(beta_list, mse_2, color='#55A868',linewidth=1.5, label='δ=0.4')
# plt.plot(beta_list, mse_3, color="#F77103", linewidth=1.5, label='δ=0.6')
# plt.plot(beta_list, mse_4, color='#C44E52', linewidth=1.5, label='δ=0.8')
# plt.xlabel("β", fontsize=10)
# plt.ylabel("MSE", fontsize=10)
# plt.title("参数敏感性分析", fontsize=8)

# plt.grid(alpha=0.3)
# plt.legend()
# plt.tight_layout()

# plt.show()

