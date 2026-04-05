# 🧠 Yapay Zeka Destekli EEG Sinyal Analiz Sistemi

Bu proje, hastaların ham EEG (Elektroansefalografi) sinyallerini analiz ederek farklı bilinç, uyku ve hastalık (epileptik nöbet vb.) durumlarını derin öğrenme yöntemleriyle otomatik olarak sınıflandıran ve detaylı frekans analizleri sunan web tabanlı bir medikal yapay zeka uygulamasıdır.

## 🚀 Proje Hakkında

Uygulama, Flask web çatısı üzerinde çalışır ve yüklenen tek boyutlu EEG zaman serisi verilerini güçlü bir pre-trained TensorFlow/Keras modeli ile işler. Tıbbi personelin veya araştırmacıların hastaya ait EEG verisini yükleyip, saniyeler içinde sinyal analitiğini ve yapay zeka tahminini görselleştirmesini hedefler. 

Dahası, uygulamada yer alan **Karşılaştırma (Compare)** modülü sayesinde, aynı hastanın veya farklı hastaların birden çok analizi üst üste konularak; genel sinyal gücü (RMS) ve Frekans Bantları (Delta, Theta, Alfa, Beta) arasındaki yüzdelik değişimler rahatça incelenebilir.

## ✨ Öne Çıkan Özellikler

*   **🔒 Kullanıcı Yönetimi:** Kayıt olma, giriş yapma ve JWT/Session bazlı güvenli kullanıcı oturum yönetimi.
*   **📊 Geçmiş Analiz Arşivi:** Her kullanıcı (doktor/araştırmacı) yaptığı analizlerin geçmişine kendi paneli (Dashboard) üzerinden ulaşabilir.
*   **🤖 Derin Öğrenme ile Sınıflandırma:** Keras ile eğitilmiş model kullanılarak EEG sinyallerinin yüksek hassasiyetle 5 farklı sınıfa ayrılması.
*   **📈 Frekans Bandı Analizi:** Orijinal dalganın Güç Spektral Yoğunluğu (PSD) Welch metodu ile çıkarılarak Delta, Theta, Alfa ve Beta dalgalarının güç ölçümleri verilir.
*   **⚖️ EEG Karşılaştırma Modülü:** Seçilen iki farklı EEG sinyali güç ve frekans bazında yüzde olarak karşılaştırılır. Değişim trendleri (artış, azalış) otomatik hesaplanır.
*   **🔌 REST API Desteği:** İstenirse Frontend görselleştirmesi için raw ve PSD datası sunan `/api/analyze_file_data/<filename>` uç noktası (endpoint) bulunur.

## 🧠 Sınıflandırma Kategorileri (Classes)

Model, sinyalleri aşağıdaki 5 ana kategoriye göre analiz edip ayırmaktadır:
- **`Z` Sınıfı:** Sağlıklı ve gözleri *açık* durumdaki bireyin EEG sinyali.
- **`O` Sınıfı:** Gözleri *kapalı*, rahatlamış birey (Belirgin Alfa dalgaları içerir).
- **`N` Sınıfı:** Normal uyku evrelerinden (Non-REM) biri.
- **`F` Sınıfı:** Nöbet (seizure) barındırmayan ancak fokal/bölgesel anormallikler gösteren dalgalar.
- **`S` Sınıfı:** Aktif nöbet (epileptik) aktivitesi içeren riskli / anizometrik dalgalar.

## 🛠️ Kullanılan Teknolojiler

**Backend (Sunucu ve API):**
- Python 3.x
- Flask (Web Framework)
- Werkzeug (Şifre hashleme, Güvenlik)

**Yapay Zeka ve Veri İşleme:**
- TensorFlow & Keras (`load_model`)
- NumPy (Veri manipülasyonu)
- SciPy (`signal.welch`, `integrate.simpson`)

**Frontend:**
- HTML5, CSS3, JavaScript
- (Jinja2 Template Engine üzerinden dinamik sayfa oluşturma)

## 📁 Proje Dosya Yapısı

```text
📦 project
 ┣ 📂 data           # (Eğitim veya test veri setleri)
 ┣ 📂 models         # Eğitimli yapay zeka modelleri (final_model.keras)
 ┣ 📂 notebooks      # Jupiter Notebook dosyaları (Ar-Ge, Model eğitimi vb.)
 ┣ 📂 static         # CSS, JS, Resim dosyaları
 ┣ 📂 templates      # HTML sayfaları (index, login, analiz, compare)
 ┣ 📂 uploads        # Kullanıcıların yüklediği .txt ham EEG dosyaları
 ┣ 📂 userData       # users.json içeren mini-veritabanı dizini
 ┗ 📜 app.py         # ANA UYGULAMA (Flask sunucusu)
