"""
Adım 1 — Veri Yükleme ve Temizleme

Problem:
    Geçmiş saatlik enerji tüketim verisinden ileriye dönük tahmin ve enerji planlaması.
    Uygulama alanları: elektrik üretim planlama, şebeke dengeleme, faturalama optimizasyonu.

Veri seti:
    UCI Household Power Consumption
    https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
    Hedef değişken: Global_active_power (kW)

Model:
    LSTM (Long Short-Term Memory) — Tensorflow/Keras
    Gradyan sönmesi problemini çözen RNN türü;
    forget / input / output kapıları ile uzun dönemli bağımlılıkları öğrenir.

Adımlar:
    1. Veri yükleme ve temizleme       <- bu dosya
    2. Kayan pencere ve ölçekleme
    3. Model eğitimi
    4. Model testi ve hata metrikleri
    5. Gelecek tahmini

Kurulum:
    pip install pandas numpy matplotlib scikit-learn tensorflow
"""

import pandas as pd # veri işleme ve analiz
import numpy as np # sayısal işlemler için kullanılır
import matplotlib.pyplot as plt # grafik çizimi için kullanılan bir kütüphane

# veri seti okuma (read dataset)
df = pd.read_csv(
    "household_power_consumption.txt", # UCI dan indirdiğimiz veri seti
    sep = ";", # dosya içerisinde bulunan sütunlar ; ile ayrılmış
    parse_dates = {"datetime": ["Date", "Time"]}, # 16/12/2006 (date)  ve 17:24:00 (time) sütunlarını birleştirerek datetime sütnu oluştur
    infer_datetime_format = True, # tarih formatını otomatik olarak tanıması için
    na_values= "?", # eksik veriler ? karekteri ile gösterildiğinden, bunu NaN (NOT A NUMBER) olarak değerlendir
    low_memory=False # bellek kullanımını azaltmak için bazı sütunlar parça parça işlenir, devre dışı bırak 
)
print(df.head())

# datetime sütununu indeks yap
df.set_index("datetime", inplace = True)
print(df.head())

# Global_active_power sütununu seç: "4.216" -> 4.216
df["Global_active_power"] = pd.to_numeric(
    df["Global_active_power"], # sayıya çevirmek istediğimiz sütun
    errors = "coerce" # sayıya çevrilemeyen değerleri örneğin boşluklar, harfler bunları NaN yap
)
# Neden bu işlemi yaptık: LSTM gibi modellerde sayısal veri kullanılması için yapıyoruz

# eksik verilerden kurtul
# sadece Global_active_power içerisindeki nana değerleri sil, eğitim esnasında hata olmasını engeller
df = df.dropna(subset = ["Global_active_power"])

# saatlik ortlaamya göre yeniden örnekleme
df_hourly = df["Global_active_power"].resample("H").mean()
print(df_hourly.head())

# zaman serisini görselleştir
plt.figure()
plt.plot(df_hourly, label = "Saatlik Enerji Tüketimi")
plt.title("Enerji Tüketimi")
plt.xlabel("Zaman")
plt.ylabel("kW")
plt.legend()
plt.show()

# saatlik yeniden örneklenmiş veriyi kaydet (2_data_preparation.py tarafından okunacak)
df_hourly.to_csv("df_hourly.csv")