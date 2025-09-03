import os
import json
import numpy as np
import time
from datetime import datetime
from flask import Flask, render_template, request, session, redirect, url_for, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from tensorflow.keras.models import load_model
from scipy.signal import welch
from scipy.integrate import simpson
from werkzeug.utils import secure_filename

# --- UYGULAMA KURULUMU ---
app = Flask(__name__)
app.secret_key = 'eeg_analiz_nihai_gizli_anahtar_v6'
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
FS = 128

# YENİ: Sınıfların anlamlarını içeren sözlük
CLASS_DESCRIPTIONS = {
    'Z': "Sağlıklı ve gözleri açık durumdaki bir bireyin EEG sinyali.",
    'O': "Gözleri kapalı, rahatlamış durumdaki bir bireyin EEG sinyali. Genellikle belirgin Alfa dalgaları içerir.",
    'N': "Uyku evrelerinden birini (Non-REM) temsil eden EEG sinyali.",
    'F': "Nöbet aktivitesi içermeyen, ancak farklı anormallikler gösterebilen bir beyin bölgesinden kaydedilmiş sinyal.",
    'S': "Nöbet (epileptik) aktivitesi içeren bir beyin bölgesinden kaydedilmiş sinyal."
}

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
def get_band_power(freqs, psd, band):
    idx_band = np.logical_and(freqs >= band[0], freqs <= band[1])
    freq_res = freqs[1] - freqs[0]
    band_power = simpson(psd[idx_band], dx=freq_res)
    return band_power

# --- ANA ROUTE'LAR ---
@app.route("/")
def home(): return redirect(url_for('login'))
@app.route("/dashboard")
def dashboard():
    if 'user_id' not in session: return redirect(url_for('login'))
    users = load_users()
    current_user = next((u for u in users if u.get('id') == session['user_id']), None)
    if not current_user:
        session.clear(); return redirect(url_for('login'))
    user_name = current_user.get('name', '')
    analysis_history = sorted(current_user.get('analyses', []), key=lambda x: x.get('date', x.get('timestamp')), reverse=True)
    return render_template("index.html", user_name=user_name, history=analysis_history)
@app.route("/analiz_et", methods=["POST"])
def analiz_et():
    if 'user_id' not in session: return redirect(url_for('login'))
    if model is None:
        flash("HATA: Sunucu taraflı bir sorun var. Analiz modeli yüklenemedi.", 'error'); return redirect(url_for('dashboard'))
    users = load_users()
    current_user = next((u for u in users if u.get('id') == session['user_id']), None)
    hasta_isim = request.form.get("hasta_isim")
    hasta_soyisim = request.form.get("hasta_soyisim")
    analiz_tarihi = request.form.get("analiz_tarihi")
    file = request.files.get("file")
    if not all([file, file.filename, hasta_isim, hasta_soyisim, analiz_tarihi]):
        flash('Lütfen tüm alanları (İsim, Soyisim, Tarih) doldurun ve bir dosya seçin.', 'error'); return redirect(url_for('dashboard'))
    try:
        safe_filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
        file.save(filepath)
        raw_signal = load_raw_signal(filepath)
        processed_data = preprocess_for_model(raw_signal)
        x_for_prediction = np.expand_dims(processed_data, (0, -1))
        pred_probs = model.predict(x_for_prediction, verbose=0)
        pred_class = CLASSES[np.argmax(pred_probs)]
        new_analysis = {"id": str(time.time()),"hasta_isim": hasta_isim,"hasta_soyisim": hasta_soyisim,"date": analiz_tarihi,"original_filename": safe_filename,"result": pred_class,"timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        current_user.setdefault('analyses', []).append(new_analysis)
        save_users(users)
        return redirect(url_for('goster_sonuc', analysis_id=new_analysis['id']))
    except Exception as e:
        flash(f'Dosya işlenirken bir hata oluştu: {str(e)}', 'error'); return redirect(url_for('dashboard'))

# DEĞİŞTİ: Artık bireysel rapor ve sınıf açıklaması da hesaplıyor
@app.route("/sonuc/<analysis_id>")
def goster_sonuc(analysis_id):
    if 'user_id' not in session: return redirect(url_for('login'))
    users = load_users()
    current_user = next((u for u in users if u.get('id') == session['user_id']), None)
    analysis = next((a for a in current_user.get('analyses', []) if a.get('id') == analysis_id), None)
    if not analysis:
        flash('Analiz bulunamadı.', 'error'); return redirect(url_for('dashboard'))
    
    analiz_basligi = f"{analysis['hasta_isim']} {analysis['hasta_soyisim']} ({analysis['date']})"
    predicted_class = analysis['result']
    
    signal = load_raw_signal(os.path.join(app.config['UPLOAD_FOLDER'], analysis['original_filename']))
    rms_value = np.sqrt(np.mean(signal**2))
    bands = {'Delta': (0.5, 4), 'Theta': (4, 8), 'Alfa': (8, 13), 'Beta': (13, 30)}
    band_powers = []
    freqs, psd = welch(signal, fs=FS, nperseg=min(len(signal), FS*2))
    
    for name, band_range in bands.items():
        power = get_band_power(freqs, psd, band_range)
        band_powers.append({ "name": name, "range": f"({band_range[0]}-{band_range[1]} Hz)", "power": f"{power:.2f}" })

    individual_report = {
        "class_description": CLASS_DESCRIPTIONS.get(predicted_class, "Tanımlanamayan EEG sinyal tipi."),
        "rms_value": f"{rms_value:.2f}",
        "band_powers": band_powers
    }
    
    return render_template("analiz.html", 
                           dosya_adi=analysis['original_filename'], 
                           sonuc=predicted_class, 
                           analiz_basligi=analiz_basligi,
                           report=individual_report)

@app.route('/compare', methods=['GET', 'POST'])
def compare():
    # ... (Bu fonksiyon değişmedi)
    if 'user_id' not in session: return redirect(url_for('login'))
    users = load_users()
    current_user = next((u for u in users if u.get('id') == session['user_id']), None)
    if not current_user:
        session.clear(); return redirect(url_for('login'))
    analysis_history = sorted(current_user.get('analyses', []), key=lambda x: x.get('date', x.get('timestamp')), reverse=True)
    if request.method == 'POST':
        selected_ids = request.form.getlist('analysis_ids')
        if len(selected_ids) != 2:
            flash('Lütfen karşılaştırmak için tam olarak 2 analiz seçin.', 'error'); return render_template("compare.html", history=analysis_history, comparison_report=None)
        analysis1 = next((a for a in analysis_history if a.get('id') == selected_ids[0]), None)
        analysis2 = next((a for a in analysis_history if a.get('id') == selected_ids[1]), None)
        if not analysis1 or not analysis2:
            flash('Seçilen analizlerden biri veya her ikisi de bulunamadı.', 'error'); return render_template("compare.html", history=analysis_history, comparison_report=None)
        
        signal1 = load_raw_signal(os.path.join(app.config['UPLOAD_FOLDER'], analysis1['original_filename'])); signal2 = load_raw_signal(os.path.join(app.config['UPLOAD_FOLDER'], analysis2['original_filename']))
        rms1 = np.sqrt(np.mean(signal1**2)); rms2 = np.sqrt(np.mean(signal2**2))
        ref_name = f"{analysis1['hasta_isim']} {analysis1['hasta_soyisim']} ({analysis1['date']})"; comp_name = f"{analysis2['hasta_isim']} {analysis2['hasta_soyisim']} ({analysis2['date']})"
        rms_comparison_text = f"Genel Sinyal Gücü <strong>{comp_name}</strong>, {ref_name}'a göre daha <strong>{'yüksek' if rms2 > rms1 else 'düşük'}</strong> bulunmuştur."
        bands = {'Delta': (0.5, 4), 'Theta': (4, 8), 'Alfa': (8, 13), 'Beta': (13, 30)}
        band_changes = []
        freqs1, psd1 = welch(signal1, fs=FS, nperseg=min(len(signal1), FS*2)); freqs2, psd2 = welch(signal2, fs=FS, nperseg=min(len(signal2), FS*2))
        for name, band_range in bands.items():
            power1 = get_band_power(freqs1, psd1, band_range); power2 = get_band_power(freqs2, psd2, band_range)
            if power1 > 1e-9:
                percent_change = ((power2 - power1) / power1) * 100
                direction = "artış" if percent_change >= 0 else "azalış"
                band_changes.append({"name": name,"range": f"({band_range[0]}-{band_range[1]} Hz)","change": f"{abs(percent_change):.0f}","direction": direction})
        report = {"header": f"<strong>{ref_name}</strong> ile <strong>{comp_name}</strong> kıyaslaması sonucunda şu farklar gözlemlenmiştir:","rms_comparison": rms_comparison_text,"band_changes": band_changes,"analysis1": analysis1,"analysis2": analysis2}
        return render_template("compare.html", history=analysis_history, comparison_report=report)
    return render_template("compare.html", history=analysis_history, comparison_report=None)

@app.route('/delete_analysis/<analysis_id>', methods=['POST'])
def delete_analysis(analysis_id):
    # ... (Bu fonksiyon değişmedi)
    if 'user_id' not in session: return redirect(url_for('login'))
    users = load_users()
    current_user = next((u for u in users if u.get('id') == session['user_id']), None)
    if current_user:
        analysis_to_delete = next((a for a in current_user.get('analyses', []) if a.get('id') == analysis_id), None)
        if analysis_to_delete:
            current_user['analyses'].remove(analysis_to_delete); save_users(users); flash('Analiz başarıyla silindi.', 'success')
        else:
            flash('Silinecek analiz bulunamadı.', 'error')
    return redirect(url_for('dashboard'))

@app.route("/api/analyze_file_data/<filename>")
def analyze_file_data(filename):
    # ... (Bu fonksiyon değişmedi)
    if 'user_id' not in session: return jsonify({"error": "Yetkisiz erişim"}), 401
    try:
        safe_filename = secure_filename(filename); filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
        if not os.path.exists(filepath): return jsonify({"error": "Dosya bulunamadı"}), 404
        raw_signal = load_raw_signal(filepath); fs = FS; nperseg_val = min(len(raw_signal), fs * 2)
        freqs, psd_values = ([], []) if nperseg_val == 0 else welch(raw_signal, fs=fs, nperseg=nperseg_val)
        return jsonify({"time_domain": raw_signal.tolist(), "psd": {"freqs": freqs.tolist(), "values": psd_values.tolist()}})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/login", methods=["GET", "POST"])
def login():
    # ... (Bu fonksiyon değişmedi)
    if 'user_id' in session: return redirect(url_for('dashboard'))
    if request.method == "POST":
        email, password = request.form['email'], request.form['password']
        users, user = load_users(), next((u for u in load_users() if u.get('email') == email), None)
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']; return redirect(url_for('dashboard'))
        else: flash('E-posta veya şifre hatalı.', 'error')
    return render_template("login.html")
@app.route("/register", methods=["POST"])
def register():
    # ... (Bu fonksiyon değişmedi)
    name, email, password = request.form['name'], request.form['email'], request.form['password']
    users = load_users()
    if any(u.get('email') == email for u in users):
        flash('Bu e-posta adresi zaten kayıtlı.', 'error'); return redirect(url_for('login'))
    new_user = {'id': len(users) + 1, 'email': email, 'name': name, 'password_hash': generate_password_hash(password), 'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'analyses': []}
    users.append(new_user); save_users(users); session['user_id'] = new_user['id']
    return redirect(url_for('dashboard'))
@app.route("/logout")
def logout():
    session.clear(); return redirect(url_for('login'))

if __name__ == "__main__":
    app.run(debug=True)