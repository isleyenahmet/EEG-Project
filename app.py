import os
import json
import numpy as np
import time
from datetime import datetime
from flask import Flask, render_template, request, session, redirect, url_for, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from tensorflow.keras.models import load_model
from scipy.signal import welch
from werkzeug.utils import secure_filename

# --- UYGULAMA KURULUMU ---
app = Flask(__name__)
app.secret_key = 'eeg_analiz_nihai_gizli_anahtar_v3' # Sürüm güncellendi
app.config['UPLOAD_FOLDER'] = "uploads"
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
USER_DATA_FILE = os.path.join('userData', 'users.json')
os.makedirs('userData', exist_ok=True)

# --- MODEL VE SABİTLER ---
try:
    model = load_model("models/final_model.keras")
    print("✅ Model başarıyla yüklendi.")
except Exception as e:
    print(f"❌ UYARI: Model yüklenemedi! Hata: {e}")
    model = None
CLASSES = ['F', 'N', 'O', 'S', 'Z']
TARGET_LEN = 4096

# --- YARDIMCI FONKSİYONLAR ---
def load_users():
    if not os.path.exists(USER_DATA_FILE) or os.path.getsize(USER_DATA_FILE) == 0: return []
    with open(USER_DATA_FILE, 'r', encoding='utf-8') as f: return json.load(f)
def save_users(users):
    with open(USER_DATA_FILE, 'w', encoding='utf-8') as f: json.dump(users, f, indent=2, ensure_ascii=False)
def load_raw_signal(path):
    x = np.loadtxt(path, dtype=float)
    if x.ndim > 1: x = x.squeeze()
    return x
def preprocess_for_model(raw_signal):
    x = raw_signal.copy()
    if len(x) > TARGET_LEN:
        start = (len(x) - TARGET_LEN) // 2
        x = x[start:start + TARGET_LEN]
    elif len(x) < TARGET_LEN:
        x = np.pad(x, (0, TARGET_LEN - len(x)), mode="constant")
    x = (x - np.mean(x)) / (np.std(x) + 1e-8)
    return x.astype(np.float32)

# --- ANA ROUTE'LAR ---
@app.route("/")
def home(): return redirect(url_for('login'))

@app.route("/dashboard")
def dashboard():
    if 'user_id' not in session: return redirect(url_for('login'))
    users = load_users() # DÜZELTME: Veri tek sefer okunuyor.
    current_user = next((u for u in users if u.get('id') == session['user_id']), None)
    if not current_user:
        session.clear(); return redirect(url_for('login'))
    user_name = current_user.get('name', '')
    analysis_history = sorted(current_user.get('analyses', []), key=lambda x: x['timestamp'], reverse=True)
    return render_template("index.html", user_name=user_name, history=analysis_history)

@app.route("/analiz_et", methods=["POST"])
def analiz_et():
    if 'user_id' not in session: return redirect(url_for('login'))
    if model is None:
        flash("HATA: Analiz modeli yüklenemedi. Lütfen terminali kontrol edin."); return redirect(url_for('dashboard'))
    
    users = load_users() # DÜZELTME: Veri tek sefer okunuyor.
    current_user = next((u for u in users if u.get('id') == session['user_id']), None)

    file, custom_name = request.files.get("file"), request.form.get("analysis_name")
    if not file or file.filename == '' or not custom_name:
        flash('Lütfen hem bir dosya seçin hem de analiz için bir isim girin.'); return redirect(url_for('dashboard'))
    try:
        safe_filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
        file.save(filepath)
        raw_signal = load_raw_signal(filepath)
        processed_data = preprocess_for_model(raw_signal)
        x_for_prediction = np.expand_dims(processed_data, (0, -1))
        pred_probs = model.predict(x_for_prediction)
        pred_class = CLASSES[np.argmax(pred_probs)]
        new_analysis = {"id": str(time.time()), "custom_name": custom_name, "original_filename": safe_filename, "result": pred_class, "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        current_user.setdefault('analyses', []).append(new_analysis)
        save_users(users) # DÜZELTME: Artık üzerinde değişiklik yapılan 'users' listesi kaydediliyor.

        return redirect(url_for('goster_sonuc', analysis_id=new_analysis['id']))
    except Exception as e:
        flash(f'Dosya işlenirken bir hata oluştu: {str(e)}'); return redirect(url_for('dashboard'))

@app.route("/sonuc/<analysis_id>")
def goster_sonuc(analysis_id):
    if 'user_id' not in session: return redirect(url_for('login'))
    
    users = load_users() # DÜZELTME: Veri tek sefer okunuyor.
    current_user = next((u for u in users if u.get('id') == session['user_id']), None)
    
    analysis = next((a for a in current_user.get('analyses', []) if a.get('id') == analysis_id), None)
    if not analysis:
        flash('Analiz bulunamadı.'); return redirect(url_for('dashboard'))
    return render_template("analiz.html", dosya_adi=analysis['original_filename'], sonuc=analysis['result'], analiz_basligi=analysis['custom_name'])

# --- API ROUTE ---
@app.route("/api/analyze_file_data/<filename>")
def analyze_file_data(filename):
    if 'user_id' not in session: return jsonify({"error": "Yetkisiz erişim"}), 401
    try:
        safe_filename = secure_filename(filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
        if not os.path.exists(filepath): return jsonify({"error": "Dosya bulunamadı"}), 404
        raw_signal = load_raw_signal(filepath)
        fs = 128
        nperseg_val = min(len(raw_signal), fs * 2)
        freqs, psd_values = ([], []) if nperseg_val == 0 else welch(raw_signal, fs=fs, nperseg=nperseg_val)
        return jsonify({"time_domain": raw_signal.tolist(), "psd": {"freqs": freqs.tolist(), "values": psd_values.tolist()}})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- GİRİŞ/KAYIT/ÇIKIŞ ROUTE'LARI ---
@app.route("/login", methods=["GET", "POST"])
def login():
    if 'user_id' in session: return redirect(url_for('dashboard'))
    if request.method == "POST":
        email, password = request.form['email'], request.form['password']
        users = load_users() # DÜZELTME: Veri tek sefer okunuyor.
        user = next((u for u in users if u.get('email') == email), None)
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']; return redirect(url_for('dashboard'))
        else: flash('E-posta veya şifre hatalı.')
    return render_template("login.html")

@app.route("/register", methods=["POST"])
def register():
    name, email, password = request.form['name'], request.form['email'], request.form['password']
    users = load_users() # DÜZELTME: Veri tek sefer okunuyor.
    if any(u.get('email') == email for u in users):
        flash('Bu e-posta adresi zaten kayıtlı.'); return redirect(url_for('login'))
    new_user = {'id': len(users) + 1, 'email': email, 'name': name, 'password_hash': generate_password_hash(password), 'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'analyses': []}
    users.append(new_user); save_users(users); session['user_id'] = new_user['id']
    return redirect(url_for('dashboard'))

@app.route("/logout")
def logout():
    session.clear(); return redirect(url_for('login'))

if __name__ == "__main__":
    app.run(debug=True)