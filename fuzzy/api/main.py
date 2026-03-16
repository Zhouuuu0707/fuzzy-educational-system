from flask import Flask, render_template, request, session, redirect, url_for,jsonify
from flask_sqlalchemy import SQLAlchemy

import numpy as np
import os, sys
from flask_wtf import FlaskForm
from wtforms import DecimalField, SubmitField
from wtforms.validators import DataRequired,NumberRange

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import os

sys.path.insert(0, BASE_DIR)

from core.system_final import run_grading_system
from core.data import *


app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)
#Flask 默认在当前文件所在目录查找 templates/ 和 static/
#template_folder：指定HTML模板文件目录
#static_folder：指定静态文件,如CSS/JS/图片的目录

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///score.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False


db = SQLAlchemy(app)
# 定义数据表
class Score(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer)
    question_id = db.Column(db.Integer)
    teacher_id = db.Column(db.Integer)
    score = db.Column(db.Float)


# 创建数据库


class UserLogin(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    role = db.Column(db.String(10))   # "student" or "teacher"
    user_id = db.Column(db.String(50))

with app.app_context():
    db.create_all()

app.secret_key = "fuzzy-grading-secret"
#secret_key：用于加密 Session Cookie 和 CSRF Token 的




@app.route("/")
def login_page():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():

    data = request.get_json()

    role = data.get("role")
    user_id = data.get("user_id")
    session["id"] = user_id
    session["role"] = role
    if not role or not user_id:
        return jsonify({"success": False, "message": "缺少参数"})

    # 写入数据库
    login_record = UserLogin(role=role, user_id=user_id)
    db.session.add(login_record)
    db.session.commit()

    return jsonify({
        "success": True,
        "message": f"{'学生' if role=='student' else '教师'} {user_id} 登录成功"
    })



class GradingForm(FlaskForm):
    # 注意：标签和变量名对应修正
    stu_num = DecimalField('学生人数', validators=[DataRequired(), NumberRange(min=1, max=1000)], places=0)
    te_num = DecimalField('教师人数', validators=[DataRequired(), NumberRange(min=1, max=100)], places=0)
    q_num = DecimalField('题目数量', validators=[DataRequired(), NumberRange(min=1, max=150)], places=0)
    q_tol = DecimalField('题目总分', validators=[DataRequired(), NumberRange(min=1, max=150)], places=0)

    submit = SubmitField('下一步：输入题目分值')

@app.route('/home', methods=['GET', 'POST'])
def input_grades():
    form = GradingForm()
    
    if form.validate_on_submit():
        # 存入 session，供下一步使用
        session['stu_num'] = int(form.stu_num.data)
        session['te_num'] = int(form.te_num.data)
        session['q_num'] = int(form.q_num.data)
        session['q_tol'] = int(form.q_tol.data)
        
        # 跳转到题目分值输入页面
        return redirect(url_for('input_questions'))
            
    return render_template('index.html', form=form)

@app.route('/input_questions', methods=['GET', 'POST'])
def input_questions():

    q_num = session.get('q_num')
    q_tol = session.get('q_tol')
    if not q_num or not q_tol:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        scores = request.form.getlist('scores[]')
        
        if len(scores) != q_num:
            return f"题目数量不匹配，需要{q_num}题，收到了{len(scores)}题", 400
        sum = 0
        try:
            scores = [float(s) for s in scores]
            for i, score in enumerate(scores):
                sum += score
                if not (0 <= score <= 100):
                    return f"第{i+1}题分值必须在0-100之间", 400
            if sum != q_tol:
                return f"题目总分不匹配，需要{q_tol}分，收到了{sum}分", 400
        except ValueError:
            return "请输入有效的数字", 400
        
        session['question_scores'] = scores

        return redirect(url_for('score_single',student_id=1))  # 跳转到评分页面
    
    return render_template('input_questions.html', q_num=q_num,q_tol = q_tol)



@app.route("/score_single/<int:student_id>", methods=["GET", "POST"])
def score_single(student_id):

    teacher_id = session.get("id")
    stu_num = session.get("stu_num")
    ques_num = session.get("q_num")
    question_scores = session.get("question_scores")

    if request.method == "POST":

        for q in range(1, ques_num+1):

            score_value = request.form.get(f"score_{q}")

            record = Score(
                student_id=student_id,
                question_id=q,
                teacher_id=teacher_id,
                score=float(score_value)
            )

            db.session.add(record)

        db.session.commit()

        # 跳到下一个学生
        if student_id < stu_num:
            return redirect(url_for("score_single", student_id=student_id+1))
        else:
            return redirect(url_for("result"))
        
    is_last_student = (student_id == stu_num)

    return render_template(
        "score_single.html",
        student_id=student_id,
        ques_num=ques_num,
        question_scores=question_scores,
        student_num = stu_num,
        is_last_student = is_last_student
    )


@app.route("/result")
def result():

    # 获取系统参数
    s_num = session.get("stu_num")   # 学生数量 S
    q_num = session.get("q_num")   # 题目数量 Q
    t_num = session.get("te_num")   # 教师数量 T

    question_scores = session.get("question_scores")
    question_scores = np.array(question_scores)

    # 初始化评分矩阵 S×Q×T
    score_matrix = np.zeros((s_num, q_num, t_num))

    # 从数据库读取所有评分
    scores = Score.query.all()

    for sc in scores:
        s = sc.student_id - 1
        q = sc.question_id - 1
        t = sc.teacher_id - 1
        score_matrix[s][q][t] = sc.score

    # 调用你的规则方法
    final_scores = run_grading_system(score_matrix,question_scores)


    final_scores = final_scores.tolist()

    return render_template(
        "result.html",
        final_scores=final_scores,
        s_num=s_num
    )

@app.route("/result_test")
def result_test():

    score_matrix = np.array(TEST_DATA).reshape(10,5,8)
    question_scores = np.array(QUESTION_SCORES)
    final_scores = run_grading_system(score_matrix,question_scores)

    return render_template(
        "result.html",
        final_scores=final_scores,
        s_num = 10
    )


@app.route('/debug', methods=['GET', 'POST'])
def debug():
    return render_template('debug.html',session=session)

if __name__ == '__main__':
    app.run(debug=True)
