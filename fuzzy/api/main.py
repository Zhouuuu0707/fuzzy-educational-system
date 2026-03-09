from flask import Flask, render_template, request, session, redirect, url_for
import numpy as np
import os, sys
from flask_wtf import FlaskForm
from wtforms import DecimalField, SubmitField
from wtforms.validators import DataRequired,NumberRange

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from core.grading_system import run_grading_system


app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)
#Flask 默认在当前文件所在目录查找 templates/ 和 static/
#template_folder：指定HTML模板文件目录
#static_folder：指定静态文件,如CSS/JS/图片的目录


app.secret_key = "fuzzy-grading-secret"
#secret_key：用于加密 Session Cookie 和 CSRF Token 的

input_data = {
   
}

class GradingForm(FlaskForm):
    # 注意：标签和变量名对应修正
    stu_num = DecimalField('学生人数', validators=[DataRequired(), NumberRange(min=1, max=100)], places=0)
    te_num = DecimalField('教师人数', validators=[DataRequired(), NumberRange(min=1, max=100)], places=0)
    q_num = DecimalField('题目数量', validators=[DataRequired(), NumberRange(min=1, max=50)], places=0)
    q_tol = DecimalField('题目总分', validators=[DataRequired(), NumberRange(min=1, max=50)], places=0)

    submit = SubmitField('下一步：输入题目分值')

@app.route('/', methods=['GET', 'POST'])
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
        # 获取所有题目分值（使用 getlist 获取数组）
        scores = request.form.getlist('scores[]')
        
        # 数据验证
        if len(scores) != q_num:
            return f"题目数量不匹配，需要{q_num}题，收到了{len(scores)}题", 400
        sum = 0
        try:
            scores = [float(s) for s in scores]
            # 验证每题分值合理性（比如 0-100 分）
            for i, score in enumerate(scores):
                sum += score
                if not (0 <= score <= 100):
                    return f"第{i+1}题分值必须在0-100之间", 400
            if sum != q_tol:
                return f"题目总分不匹配，需要{q_tol}分，收到了{sum}分", 400
        except ValueError:
            return "请输入有效的数字", 400
        
        # 保存到 session 或直接进入计算
        session['question_scores'] = scores

        return redirect(url_for('score_single'))  # 跳转到结果页
    
    return render_template('input_questions.html', q_num=q_num)



@app.route('/score_single', methods=['GET', 'POST'])
def score_single():

    # 初始化 session
    session['current_student'] = 1
    session['current_question'] = 1
    session['student_scores'] = []
    session['uncertain_input'] =[]

    total_students = session['stu_num']
    total_questions = session['q_num']

    total_steps = total_questions *total_students
    current_step = session['current_question'] + (session['current_student'] - 1) * total_questions
    progress_percent = int((current_step / total_steps) * 100)


    if request.method == 'POST':
        d = float(request.form['score_d'])
        w = [float(request.form[f'w{i}']) for i in range(1, 10)]

        session['student_scores'].append({d})
        session['uncertain_input'].append({w})

        # 更新题号 / 学生号
        session['current_question'] += 1
        if session['current_question'] > total_questions:
            session['current_question'] = 1
            session['current_student'] += 1

        # 全部评分完成
        if session['current_student'] > total_students:
            return redirect(url_for('result'))

        session.modified = True
        return redirect(url_for('score_single'))

    return render_template(
        'score_single.html',
        student_id=session['current_student'],
        question_id=session['current_question'],
        total_students=total_students,
        total_questions=total_questions,
        current_step=current_step,
        total_steps=total_steps,
        progress_percent=progress_percent
    )
@app.route('/debug', methods=['GET', 'POST'])
def debug():
    return render_template('debug.html',session=session)

if __name__ == '__main__':
    app.run(debug=True)
