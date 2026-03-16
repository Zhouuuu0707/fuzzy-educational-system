from grading_system import *
import numpy as np
from rule import *
from module_verify import *
from scipy.stats import spearmanr,ks_2samp

full_score = [10,15,20,25,30]
ns = 10
nt = 10
nq = 5
g = generate_score(S=ns, Q=nq, T=nt, seed=32,full_score=full_score)
g = np.array(g).reshape(ns,nq,nt)


print("**********对原始评分求算术平均**********")
out_score_mean = np.sum(g,axis=1).mean(axis=1)

result1,s = generate_score_interval(g, full_score)
result2 = generate_neighbor_interval(g,full_score)
# icc = compute_icc(g)
# print('原始矩阵的icc',icc)
# print("**********KS检验**********")
# ks_matrix, p_matrix = compute_teacher_ks(g)
# ks_mean = mean_ks_stat(ks_matrix)
# print("KS均值",ks_mean)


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
print("本文方法试验",out_score_standard)

print("*******Baseline实验数据*******")
score_median = np.median(np.sum(g,axis=1),axis=1)
print("求中位数:",score_median)


from scipy.stats import trim_mean

score_jieduan = trim_mean(np.sum(g,axis=1),0.1,axis=1)
print("求截断均值：",score_jieduan)


from scipy.stats.mstats import winsorize
score_winsorized = winsorize(np.sum(g,axis=1),limits=[0.05,0.05],axis=1).mean(axis=1)
print("winsorize:",score_winsorized)



from rule import G_normalize
g = G_normalize(g,full_score)
S,Q,T = g.shape
total_score = np.sum(full_score)


mean_qt = g.mean(axis=0, keepdims=True)
std_qt = g.std(axis=0, keepdims=True)
Z = (g - mean_qt) / (std_qt + 1e-8)

Z_mean = Z.mean(axis=2)   

score_q = np.zeros((S, Q))

for q in range(Q):
    zq = Z_mean[:, q]
    score_q[:, q] = (zq - zq.min()) / (zq.max() - zq.min() + 1e-8)

score_z = (score_q * full_score).sum(axis=1)
print("z-score标准化聚合:", score_z)



def gaussian_truth_inference(g, full_score, max_iter=50, tol=1e-6):

    g = np.array(g, dtype=float)
    S, Q, T = g.shape
    total_score = np.sum(full_score)
    score_st = np.sum(g, axis=1)  # (S,T)

    z = score_st.mean(axis=1)
    sigma2 = np.ones(T)

    for _ in range(max_iter):

        z_old = z.copy()

        weight = 1 / (sigma2 + 1e-8)
        z = np.sum(score_st * weight, axis=1) / np.sum(weight)

        for t in range(T):
            sigma2[t] = np.mean((score_st[:, t] - z) ** 2)
        if np.linalg.norm(z - z_old) < tol:
            break

    # Step4 映射到总分区间
    z = (z - z.min()) / (z.max() - z.min() + 1e-8)
    z = z * total_score

    return z

score_gt = gaussian_truth_inference(g, full_score)

print("Gaussian Truth Inference基线结果:", score_gt)


print("和多种baselines计算MSE指标：")
print("中位数与Mean的MSE：",compute_mse(out_score_mean,score_median))
print("截断均值与Mean的MSE：",compute_mse(out_score_mean,score_jieduan))
print("z-score标准化聚合值与Mean的MSE：",compute_mse(out_score_mean,score_z))
print("连续真值推断与Mean的MSE：",compute_mse(out_score_mean,score_gt))
print("本文方法与Mean的MSE：",compute_mse(out_score_standard,out_score_mean))


print("和多种baselin计算Spearman相关系数：")
print("中位数与Mean的Spearman相关系数：",spearmanr(out_score_mean,score_median)[0])
print("截断均值与Mean的Spearman相关系数：",spearmanr(out_score_mean,score_jieduan)[0])
print("z-score标准化聚合值与Mean的Spearman相关系数：",spearmanr(out_score_mean,score_z)[0])
print("连续真值推断与Mean的Spearman相关系数：",spearmanr(out_score_mean,score_gt)[0])
print("本文方法与Mean的Spearman相关系数：",spearmanr(out_score_mean,out_score_standard)[0])


print("和多种baselines计算KS指标：")
print("中位数与Mean的KS值：",ks_2samp(out_score_mean,score_median)[0])
print("截断均值与Mean的KS值：",ks_2samp(out_score_mean,score_jieduan)[0])
print("z-score标准化聚合值与Mean的KS值：",ks_2samp(out_score_mean,score_z)[0])
print("连续真值推断与Mean的KS值：",ks_2samp(out_score_mean,score_gt)[0])
print("本文方法与Mean的KS值：",ks_2samp(out_score_mean,out_score_standard)[0])





import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
# 橙色系颜色
colors = [
    "#1f77b4",  # 浅橙
    "#ff7f0e",  # 杏橙
    "#2ca02c",  # 深橙
    "#d62728",  # 亮橙
    "#9467bd",  # 焦橙
    "#000000"   # 棕橙
]


students = np.arange(1, len(out_score_standard)+1)

plt.figure(figsize=(5,3),dpi=300)

plt.plot(students, out_score_mean, 'o-',color = colors[0],linewidth=1, label='算术平均',markersize = 2)
plt.plot(students, score_median, 's-', color = colors[1],linewidth=1, label='中位数',markersize = 2)
plt.plot(students, score_z, '^-',color = colors[2], linewidth=1, label='Z-score',markersize = 2)
plt.plot(students, score_gt, 'D-', linewidth=1,color = colors[5], label='连续真值推断',markersize = 2)
plt.plot(students, score_jieduan, 'v-', linewidth=1, color = colors[4],label='截尾平均',markersize = 2)
plt.plot(students, out_score_standard, '*-', linewidth=1.5,color = colors[3], label='本文方法',markersize = 2)

plt.xlabel("学生编号", fontsize=8)
plt.ylabel("最终评分", fontsize=8)
plt.title("不同评分方法下学生最终成绩对比图", fontsize=10)

plt.xticks(students)
plt.legend(
    loc='upper left',
    bbox_to_anchor=(1.02,1),
    fontsize=5,
    frameon=False
)
plt.grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()




print("**********消融实验 M1**********")
out_score_m1 = run_system_ablation_m1(input_data2)
print("消融实验M1的结果：",out_score_m1)
mse_m1_2 = compute_mse(out_score_standard,out_score_m1)
print("消融实验M1和标准系统函数的mse值：",mse_m1_2)
rho,p = spearmanr(out_score_standard,out_score_m1)
print("消融实验M1和标准系统函数的spearman值：",rho)
rfr = compute_rank_flip_rate(out_score_standard,out_score_m1)
print("消融实验M1和标准系统函数的rfr值：",rfr)
print("\n")



print("**********消融实验 M3**********")
out_score_m3 = run_system_ablation_m3(input_data2)
print("消融实验M3的结果：",out_score_m3)
mse_m3 = compute_mse(out_score_standard,out_score_m3)
print("消融实验M3和标准系统函数的mse值：",mse_m3)
rho,p = spearmanr(out_score_standard,out_score_m3)
rfr = compute_rank_flip_rate(out_score_standard,out_score_m3)
print("消融实验M3和标准系统函数的rfr值：",rfr)
print("消融实验M3和标准系统函数的spearmanr值：",rho)
print("\n")

print("**********消融实验 M5**********")
out_score_m5 = run_system_ablation_m5(input_data2)
print("消融实验M5的结果：",out_score_m5)
mse_m5 = compute_mse(out_score_standard,out_score_m5)
print("消融实验M5和标准系统函数的mse值：",mse_m5)
rho,p = spearmanr(out_score_standard,out_score_m5)
rfr = compute_rank_flip_rate(out_score_standard,out_score_m5)
print("消融实验M5和标准系统函数的spearmanr值：",rho)
print("消融实验M5和标准系统函数的rfr值：",rfr)
print("\n")



import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
# 橙色系颜色
colors = [
    "#1f77b4",  # 浅橙
    "#ff7f0e",  # 杏橙
    "#2ca02c",  # 深橙
    "#d62728",  # 亮橙
    "#9467bd",  # 焦橙
    "#000000"   # 棕橙
]


students = np.arange(1, len(out_score_standard)+1)

plt.figure(figsize=(5,3),dpi=300)

plt.plot(students, out_score_m1, 'o-',color = colors[0],linewidth=1, label='消融模块一',markersize = 2)
plt.plot(students, out_score_m3, 's-', color = colors[1],linewidth=1, label='消融模块三',markersize = 2)
plt.plot(students, out_score_m5, '^-',color = colors[2], linewidth=1, label='消融模块五',markersize = 2)
plt.plot(students, out_score_standard, '*-', linewidth=1.5,color = colors[3], label='本文方法',markersize = 2)

plt.ylim(50, 95)


plt.xlabel("学生编号", fontsize=8)
plt.ylabel("最终评分", fontsize=8)
plt.title("消融实验中学生最终成绩对比图", fontsize=10)

plt.xticks(students)
plt.legend(
    loc='upper left',
    bbox_to_anchor=(1.02,1),
    fontsize=5,
    frameon=False
)
plt.grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()


print("**********拉格朗日插值**********")
# out_score_1 = run_grading_system(input_data1)
out_score_2 = run_grading_system(input_data2)
print("out_score_2",out_score_2)
print("\n")
print("**********MFRM**********")
out_score_mfrm = run_grading_system_mfrm(input_data2)
print("out_score_mfrm",out_score_mfrm)
mse_teacher_transform = compute_mse(out_score_2,out_score_mfrm)
print("mse_teacher_transform:",mse_teacher_transform)

mse_r1 = compute_mse(out_score_mean,out_score_mfrm)
mse_r2 = compute_mse(out_score_mean,out_score_2)
print("mse_r1",mse_r1)
print("mse_r2",mse_r2)

print("**********教师历史评分波动性实验**********")
mse_sc , flip_sc = teacher_subset_stability(input_data1,run_grading_system,n_repeat=nt)
print('mse:',mse_sc)
print('flip:',flip_sc)

print("**********评分等级邻域模糊扩散实验**********")
mse_nei , flip_nei = teacher_subset_stability(input_data2, run_grading_system,n_repeat=nt)
print('mse:',mse_nei)
print('flip:',flip_nei)



#参数敏感度实验
alpha_list = [0.2,0.4,0.6,0.8,1.0]

alpha_mse = []
alpha_rfr = []
for gamma in alpha_list:
    result_gamma,sigma = generate_score_interval(g, full_score, alpha=gamma)
    input_data_alpha = {
        "num_students":ns,
        "num_teachers":nt,
        "num_questions":nq,
        "student_scores":g,
        "uncertain_input":result_gamma,
        "question_scores":full_score
    }
    out_score_alpha = run_grading_system(input_data_alpha)
    mse_alpha = compute_mse(out_score_mean,out_score_alpha)
    rfr = compute_rank_flip_rate(out_score_mean,out_score_alpha)
    alpha_mse.append(mse_alpha)
    alpha_rfr.append(rfr)
    # print("当前alpha为：",gamma,"，mse为：",mse_alpha,"，rfr为：",rfr)
print(alpha_mse,alpha_rfr)


import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
matplotlib.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

plt.figure()
plt.plot(alpha_list, alpha_mse, color = "#ff7f0e" , marker='o', label="MSE")
plt.ylim(4,13)
plt.xlabel("α")
plt.ylabel("数值")
plt.title("参数敏感性实验")
plt.legend()
plt.grid(True)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.show()

delta_list = [0.2,0.4,0.6,0.8]
beta_list = [0.2,0.4,0.6,0.8]


fun2_mse = []
func2_rfr = []
for delta in delta_list:
    for beta in beta_list:    
        result_gamma = generate_neighbor_interval(g, full_score, delta=delta, beta=beta)
        input_data = {
            "num_students":ns,
            "num_teachers":nt,
            "num_questions":nq,
            "student_scores":g,
            "uncertain_input":result_gamma,
            "question_scores":full_score
        }
        out_score_gamma = run_grading_system(input_data)
        mse_gamma = compute_mse(out_score_mean,out_score_gamma)
        rfr = compute_rank_flip_rate(out_score_mean,out_score_gamma)
        fun2_mse.append(mse_gamma)
        func2_rfr.append(rfr)
        # print("当前alpha为：",gamma,"，mse为：",mse_alpha,"，rfr为：",rfr)
print(np.array(fun2_mse),np.array(func2_rfr))


import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
matplotlib.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
mse_1 = fun2_mse[0:4]
mse_2 = fun2_mse[4:8]
mse_3 = fun2_mse[8:12]
mse_4 = fun2_mse[12:16]


plt.figure(figsize=(4,3), dpi=300)

plt.plot(beta_list, mse_1,color='#4C72B0', linewidth=1.5, label='δ=0.2')
plt.plot(beta_list, mse_2, color='#55A868',linewidth=1.5, label='δ=0.4')
plt.plot(beta_list, mse_3, color="#F77103", linewidth=1.5, label='δ=0.6')
plt.plot(beta_list, mse_4, color='#C44E52', linewidth=1.5, label='δ=0.8')
plt.xlabel("β", fontsize=10)
plt.ylabel("MSE", fontsize=10)
plt.title("参数敏感性分析", fontsize=8)

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()

