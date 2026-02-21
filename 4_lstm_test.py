"""
Adım 4 — Model Testi ve Performans Değerlendirmesi

    Kaydedilen modeli test verisi üzerinde çalıştırır.
    MAE ve RMSE metrikleri hesapla, gerçek vs tahmin grafiğini çizdirir.
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model # egitilen modeli yüklemek için
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# verileri ve modeli yükle
X_test = np.load("X_test.npy") # test verisinin giriş dizisini yükle
y_test = np.load("y_test.npy") # test verisinin gerçek (y) çıktıları

model = load_model("lstm_model.h5") # eğitilen lstm modelini yükle
scaler = joblib.load("scaler.save") # normalizyon sırasında kullanılan scaler nesnesini tekrar yükler

# tahmin yap
# model test verisi ile tahmin yapar ancak çıktıları 0 ile 1 arasında olacaktır
y_pred_scaled = model.predict(X_test) 

# tahmin ve gerçek değerleri geri ölçeklendirilir
y_pred = scaler.inverse_transform(y_pred_scaled) # model çıktıları (modelin tahminleri) gerçek değerine döndürülür
y_true = scaler.inverse_transform(y_test)

# hata metrikleri
mae = mean_absolute_error(y_true, y_pred) # ortalama mutlak hata: ne kadar sapma oldugunu gösterir
rmse = np.sqrt(mean_squared_error(y_true, y_pred)) # kök ortalama kare hata

print(f"MAE: {mae}")
print(f"RMSE: {rmse}")

# ilk 200 tahminin grafigini çizdir
plt.figure()
plt.plot(y_true[:200], label = "Gerçek", linewidth = 2)
plt.plot(y_pred[:200], label = "Tahmin", linestyle = "--")
plt.title("Gerçek vs Tahmin")
plt.xlabel("Saat")
plt.ylabel("Güç Tüketimi")
plt.legend()
plt.show()