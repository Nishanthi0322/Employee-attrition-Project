"""
Employee Attrition Prediction & HR Analytics System
Flask Application - MySQL Version
Dataset: Employee_Attrition_Filled_AllColumns.csv (20,000 records)
"""

import os
import csv
import json
import bcrypt
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
import joblib
import pymysql
import pymysql.cursors
from functools import wraps
from flask import (Flask, render_template, request, redirect,
                   url_for, session, flash, jsonify)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'attrition_secret_2024_enterprise')

MODEL_PATH      = os.path.join(BASE_DIR, 'models', 'attrition_model.pkl')
ANALYTICS_PATH  = os.path.join(BASE_DIR, 'models', 'analytics.json')
FEAT_IMP_PATH   = os.path.join(BASE_DIR, 'models', 'feature_importance.json')
DEPT_ROLES_PATH = os.path.join(BASE_DIR, 'models', 'dept_roles.json')

DB_CONFIG = {
    'host':        os.getenv('DB_HOST', 'localhost'),
    'user':        os.getenv('DB_USER', 'root'),
    'password':    os.getenv('DB_PASSWORD', ''),
    'database':    os.getenv('DB_NAME', 'attrition_db'),
    'port':        int(os.getenv('DB_PORT', 3306)),
    'cursorclass': pymysql.cursors.DictCursor,  # noqa
    'autocommit':  True
}

print("[*] Loading ML model...")
pkg            = joblib.load(MODEL_PATH)
model          = pkg['model']
scaler         = pkg['scaler']
label_encoders = pkg['label_encoders']
FEATURE_COLS   = pkg['feature_cols']
CATEGORICAL    = pkg['categorical']
ALL_DEPTS      = sorted(pkg['all_departments'])
ALL_ROLES      = sorted(pkg['all_jobroles'])  # noqa

with open(ANALYTICS_PATH)  as af: ANALYTICS  = json.load(af)
with open(FEAT_IMP_PATH)   as ff: FEAT_IMP   = json.load(ff)
with open(DEPT_ROLES_PATH) as df: DEPT_ROLES = json.load(df)

# ── Load Employee Lookup at startup ──
EMP_LOOKUP = {}
try:
    emp_csv = os.path.join(BASE_DIR, 'dataset', 'Employee_Attrition_Filled_AllColumns.csv')
    with open(emp_csv, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            EMP_LOOKUP[str(row['Employee_ID']).strip().upper()] = {
                'age':               int(float(row.get('Age', 30))),
                'gender':            str(row.get('Gender', 'Male')),
                'department':        str(row.get('Department', 'IT')),
                'job_level':         int(float(row.get('Job_Level', 2))),
                'years_at_company':  round(float(row.get('Years_at_Company', 5))),
                'monthly_income':    round(float(row.get('Monthly_Income', 50000))),
                'performance_rating':int(float(row.get('Performance_Rating', 3))),
                'job_satisfaction':  int(float(row.get('Job_Satisfaction', 3))),
                'work_life_balance': int(float(row.get('Work_Life_Balance', 3))),
                'avg_work_hours':    round(float(row.get('Average_Work_Hours', 55)), 1),
                'projects_handled':  int(float(row.get('Projects_Handled', 5))),
                'training_hours':    round(float(row.get('Training_Hours', 20))),
                'absenteeism_days':  int(float(row.get('Absenteeism_Days', 5))),
                'burnout':           int(float(row.get('Burnout_Self_Report', 3))),
                'engagement':        round(float(row.get('Engagement_Index', 3)), 1),
                'workload':          round(float(row.get('Workload_Index', 20)), 1),
                'stress':            round(float(row.get('Stress_Score', 15)), 1),
                'stability':         round(float(row.get('Stability_Score', 5)), 1),
                'attrition':         str(row.get('Attrition', 'No')),
            }
    print(f"[*] Employee lookup loaded: {len(EMP_LOOKUP)} records.")
except Exception as emp_err:
    print(f"[!] Employee lookup error: {emp_err}")

print("[*] Model loaded successfully.")


def get_db():
    return pymysql.connect(**DB_CONFIG)


def test_db_connection():
    try:
        conn = get_db()
        conn.close()
        print("[*] MySQL connected successfully.")
        return True
    except Exception as db_err:
        print(f"[!] MySQL connection failed: {db_err}")
        return False


test_db_connection()


def login_required(role=None):
    def decorator(view_func):
        @wraps(view_func)
        def decorated(*args, **kwargs):
            if 'user_id' not in session:
                flash('Please log in to continue.', 'warning')
                return redirect(url_for('login'))
            if role and session.get('role') != role:
                flash('Access denied.', 'danger')
                return redirect(url_for('login'))
            return view_func(*args, **kwargs)
        return decorated
    return decorator


def encode_value(col, val):
    le = label_encoders.get(col)
    if le is None:
        return int(val)
    val_str = str(val)
    if val_str in le.classes_:
        return int(le.transform([val_str])[0])
    return 0


def predict_attrition(form_data: dict) -> dict:
    age         = int(form_data.get('age', 30))
    dept        = str(form_data.get('department', ALL_DEPTS[0]))
    monthly_inc = float(form_data.get('monthly_income', 50000))
    job_sat     = int(form_data.get('job_satisfaction', 3))
    years_co    = int(form_data.get('years_at_company', 5))
    wlb         = int(form_data.get('work_life_balance', 3))
    perf        = int(form_data.get('performance_rating', 3))
    job_level   = int(form_data.get('job_level', 2))
    absenteeism = int(form_data.get('absenteeism_days', 5))
    gender      = str(form_data.get('gender', 'Male'))
    projects    = int(form_data.get('projects_handled', 5))
    work_hours  = float(form_data.get('avg_work_hours', 55))
    training    = int(form_data.get('training_hours', 20))
    burnout     = int(form_data.get('burnout_self_report', 3))
    workload    = float(form_data.get('workload_index', 20))
    engagement  = float(form_data.get('engagement_index', 3))
    stress      = float(form_data.get('stress_score', 15))
    stability   = float(form_data.get('stability_score', 5))
    sal_hike    = int(form_data.get('salary_hike', 15))
    yrs_promo   = int(form_data.get('years_since_promotion', 1))
    mgr_rating  = int(form_data.get('manager_rating', 3))
    travel      = str(form_data.get('business_travel', 'Rare'))
    marital     = str(form_data.get('marital_status', 'Single'))
    education   = str(form_data.get('education_level', 'Graduate'))
    remote      = str(form_data.get('remote_work', 'No'))
    total_exp   = int(form_data.get('total_working_years', 8))
    yrs_role    = int(form_data.get('years_in_role', 3))
    hourly_rate = float(form_data.get('hourly_rate', 200))
    stock       = int(form_data.get('stock_option', 1))
    health      = int(form_data.get('health_score', 70))
    overtime    = str(form_data.get('overtime', 'No'))
    env_sat     = int(form_data.get('env_satisfaction', 3))
    rel_sat     = int(form_data.get('rel_satisfaction', 3))

    # Engineered features
    income_per_yr = monthly_inc / (years_co + 1)
    sat_score     = (job_sat + wlb) / 2
    ot_flag       = 1 if work_hours > 55 else 0
    high_absent   = 1 if absenteeism > 8 else 0
    low_sal_flag  = 1 if monthly_inc < 40000 else 0
    stagnant_role = 1 if years_co > 5 else 0
    high_wh       = 1 if work_hours > 60 else 0
    career_score  = job_level * perf
    tenure_risk   = 1 if (years_co < 2 or years_co > 15) else 0
    burnout_risk  = burnout * workload
    eng_risk      = 5 - engagement

    raw = {
        'Age':                age,
        'Gender_Enc':         encode_value('Gender', gender),
        'Department_Enc':     encode_value('Department', dept),
        'Job_Level':          job_level,
        'Monthly_Income':     monthly_inc,
        'Years_at_Company':   years_co,
        'Performance_Rating': perf,
        'Job_Satisfaction':   job_sat,
        'Work_Life_Balance':  wlb,
        'Average_Work_Hours': work_hours,
        'Projects_Handled':   projects,
        'Training_Hours':     training,
        'Absenteeism_Days':   absenteeism,
        'Burnout_Self_Report':burnout,
        'Workload_Index':     workload,
        'Engagement_Index':   engagement,
        'Stress_Score':       stress,
        'Stability_Score':    stability,
        'IncomePerYear':      income_per_yr,
        'SatisfactionScore':  sat_score,
        'OvertimeFlag':       ot_flag,
        'HighAbsenteeism':    high_absent,
        'LowSalaryFlag':      low_sal_flag,
        'StagnantRole':       stagnant_role,
        'HighWorkHours':      high_wh,
        'CareerScore':        career_score,
        'TenureRisk':         tenure_risk,
        'BurnoutRisk':        burnout_risk,
        'EngagementRisk':     eng_risk,
    }

    x_vec = pd.DataFrame([[raw.get(col, 0) for col in FEATURE_COLS]], columns=FEATURE_COLS)
    prob  = float(model.predict_proba(x_vec)[0][1])
    pred  = 'Yes' if prob >= 0.5 else 'No'
    risk  = 'High' if prob >= 0.65 else 'Medium' if prob >= 0.35 else 'Low'

    reasons = []
    if job_sat <= 2:
        reasons.append({'icon': '😞', 'text': f'Low Job Satisfaction (Score: {job_sat}/5)', 'severity': 'high'})
    if work_hours > 60:
        reasons.append({'icon': '⏰', 'text': f'High Working Hours ({work_hours:.1f} hrs) — Burnout risk', 'severity': 'high'})
    if monthly_inc < 40000:
        reasons.append({'icon': '💰', 'text': f'Below-average Monthly Income (₹{monthly_inc:,.0f})', 'severity': 'medium'})
    if wlb <= 2:
        reasons.append({'icon': '⚖️', 'text': f'Poor Work-Life Balance (Score: {wlb}/5)', 'severity': 'high'})
    if burnout >= 4:
        reasons.append({'icon': '🔥', 'text': f'High Burnout Self Report ({burnout}/5)', 'severity': 'high'})
    if absenteeism > 10:
        reasons.append({'icon': '📅', 'text': f'High Absenteeism ({absenteeism} days)', 'severity': 'medium'})
    if engagement <= 2:
        reasons.append({'icon': '📉', 'text': f'Low Engagement Index ({engagement})', 'severity': 'medium'})
    if years_co < 2:
        reasons.append({'icon': '🆕', 'text': f'New Employee ({years_co} yrs) — Onboarding risk', 'severity': 'low'})
    if stress > 18:
        reasons.append({'icon': '😰', 'text': f'High Stress Score ({stress:.1f})', 'severity': 'medium'})
    if not reasons:
        reasons.append({
            'icon': '✅' if risk == 'Low' else '⚠️',
            'text': 'Employee shows strong engagement indicators' if risk == 'Low' else 'Multiple minor risk factors combined',
            'severity': 'low' if risk == 'Low' else 'medium'
        })

    return {
        'prediction': pred,
        'risk_level': risk,
        'probability': round(prob * 100, 2),
        'reasons': reasons,
        'feature_importance': FEAT_IMP
    }


def get_recent_predictions(limit=10):
    try:
        conn = get_db()
        with conn.cursor() as cursor:
            cursor.execute("SELECT * FROM predictions ORDER BY created_at DESC LIMIT %s", (limit,))
            rows = cursor.fetchall()
        conn.close()
        return rows
    except Exception as read_err:
        print(f"[!] DB read error: {read_err}")
        return []


@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('admin_dashboard') if session.get('role') == 'admin' else url_for('hr_dashboard'))
    return render_template('home.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        try:
            conn = get_db()
            with conn.cursor() as cursor:
                cursor.execute("SELECT * FROM users WHERE username=%s", (username,))
                user = cursor.fetchone()
            conn.close()
        except Exception as login_err:
            flash(f'Database error: {login_err}', 'danger')
            return render_template('login.html')
        if user and bcrypt.checkpw(
            password.encode('utf-8'),
            user['password'].encode('utf-8')
        ):
            session['user_id']  = user['id']
            session['username'] = user['username']
            session['role']     = user['role']
            flash(f"Welcome back, {user['username']}!", 'success')
            return redirect(url_for('admin_dashboard') if user['role'] == 'admin' else url_for('hr_dashboard'))
        flash('Invalid username or password.', 'danger')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))


@app.route('/admin')
@login_required(role='admin')
def admin_dashboard():
    return render_template('admin_dashboard.html', analytics=ANALYTICS,
                           recent_predictions=get_recent_predictions(8),
                           username=session.get('username'))


@app.route('/hr')
@login_required(role='hr')
def hr_dashboard():
    return render_template('hr_dashboard.html', departments=ALL_DEPTS,
                           job_roles=ALL_ROLES, dept_roles=DEPT_ROLES,
                           emp_data=EMP_LOOKUP,
                           username=session.get('username'),
                           recent=get_recent_predictions(5))


@app.route('/predict', methods=['POST'])
@login_required()
def predict():
    form_data     = request.form.to_dict()
    employee_name = form_data.get('employee_name', 'Unknown')
    result        = predict_attrition(form_data)
    try:
        conn = get_db()
        with conn.cursor() as cursor:
            cursor.execute(
                """INSERT INTO predictions (user_id, employee_name, employee_data,
                   prediction, risk_level, probability, reasons)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (session['user_id'], employee_name, json.dumps(form_data),
                 result['prediction'], result['risk_level'],
                 result['probability'], json.dumps(result['reasons']))
            )
        conn.commit()
        conn.close()
    except Exception as save_err:
        print(f"[!] Save error: {save_err}")
    return render_template('prediction_result.html', result=result,
                           form_data=form_data, employee_name=employee_name,
                           departments=ALL_DEPTS, job_roles=ALL_ROLES,
                           dept_roles=DEPT_ROLES, username=session.get('username'))


@app.route('/api/analytics')
@login_required(role='admin')
def api_analytics():
    return jsonify(ANALYTICS)


@app.route('/api/dept_roles')
def api_dept_roles():
    return jsonify(DEPT_ROLES)


@app.route('/history')
@login_required(role='admin')
def history():
    try:
        conn = get_db()
        with conn.cursor() as cursor:
            cursor.execute("SELECT * FROM predictions ORDER BY created_at DESC")
            predictions = cursor.fetchall()
        conn.close()
    except Exception as hist_err:
        print(f"[!] DB error: {hist_err}")
        predictions = []
    return render_template('history.html', predictions=predictions,
                           username=session.get('username'))


@app.template_filter('fromjson')
def fromjson_filter(value):
    try:
        return json.loads(value) if value else []
    except Exception:
        return []


if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  Employee Attrition Prediction System")
    print("  Dataset : Employee_Attrition_Filled_AllColumns.csv")
    print("  Records : 20,000")
    print("  Open    : http://127.0.0.1:5000")
    print("  Admin   : admin / admin123")
    print("  HR      : hr    / hr123")
    print("=" * 55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)