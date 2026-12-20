#%% 1. Docstring
"""
Müşteri Kaybı (Churn) Tahmini Projesi

Amaç:
Müşterilerin aboneliklerini bırakıp bırakmayacağını
makine öğrenmesi modelleriyle tahmin etmek.

Kullanılan kütüphaneler:
- pandas: Veri işleme
- numpy: Sayısal işlemler
- scikit-learn: Makine öğrenmesi ve veri ön işleme

Çalıştırma adımları:
1. Gerekli kütüphaneler yüklenir.
2. Python dosyası çalıştırılır.
3. Veri seti oluşturulur ve incelenir.
4. Modeller eğitilir ve değerlendirilir.
"""

#2.veri seti oluşturma
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


np.random.seed(42)

musteri_sayisi = 200

veri = {
    "yas": np.random.randint(18, 65, musteri_sayisi),

    "gelir": np.random.randint(15000, 100000, musteri_sayisi),

    "abonelik_suresi": np.random.randint(1, 60, musteri_sayisi),

    "destek_talebi_sayisi": np.random.randint(0, 10, musteri_sayisi),

    "sehir": np.random.choice(
        ["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya"],
        musteri_sayisi
    ),

    "uyelik_tipi": np.random.choice(
        ["Standart", "Premium", "Temel"],
        musteri_sayisi
    ),

    "churn": np.random.randint(0, 2, musteri_sayisi)
}

df = pd.DataFrame(veri)
# Veri setini CSV dosyasına kaydedelim.
df.to_csv("musteri_veri_seti.csv", index=False)


#3. veri seti ilk satırlarını, satır-sütun sayısını ve 
# hedef değişken dağılımını inceleyelim.


# İlk 5 satırı görüntüleyelim.
print(df.head())

# Satır ve sütun sayısını görüntüleyelim.
print(df.shape)

# Hedef değişkenin dağılımını inceleyelim.
print(df["churn"].value_counts())

# Hedef değişkenin yüzdelik dağılımını inceleyelim.
print(df["churn"].value_counts(normalize=True))

# 4. Eksik değerleri kontrol edelim.
print(df.isnull().sum())

#5. kategorik değişkenleri One-Hot Encoding veya uygun bir 
# yöntemle sayısal forma dönüştürelim.
print(df.dtypes)

# Üyelik tiplerini sayısal değerlere dönüştürelim. Burada label encoding yöntemi kullanılabilir çünkü üyelik tipleri arasında hiyerarşik bir ilişki vardır.
#ama ben veri biliminde öğrendiğim mapping yöntemi ile yapacağım.
uyelik_mapping = {
    "Premium": 3,
    "Standart": 2,
    "Temel": 1
}

df["uyelik_tipi"] = df["uyelik_tipi"].map(uyelik_mapping)

print(df["uyelik_tipi"].unique())

df = pd.get_dummies(
    df,
    columns=["sehir"],
    drop_first=True,
    dtype=int
)

print(df.head())

# 6.sayısal değer ölçeklendirme
# Ölçekleme işlemini 9. görevde modelleri oluştururken Pipeline içerisine ekleyeceğiz.

#7. yeni bir özellik oluşturma

df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
print(df.head())
print(df["destek_talebi_var_mi"].value_counts())


# 8. Veri setini Train validation ve test kümelerine ayıralım.
X = df.drop("churn", axis=1)

y = df["churn"]

# Verinin %70'ini eğitim, %30'unu geçici veri olarak ayıralım.
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Geçici veriyi validation ve test olarak ikiye bölelim.
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print(f"X_train : {X_train.shape}")
print(f"X_val : {X_val.shape}")
print(f"X_test : {X_test.shape}")

"""
X_train : (160, 10)
X_val : (24, 10)
X_test : (16, 10)
"""

# 9. Modelleri oluşturma ve değerlendirme
#En az 2 model eğitin. Önerilen modeller: Logistic Regression ve KNN. İsterseniz Decision Tree modelini bonus olarak ekleyebilirsiniz.

    #1. Logistic Regression Modeli
logistic_model = Pipeline([
    ("scaler",MinMaxScaler()),
    ("logistic",LogisticRegression())
])

    #2. KNN Modeli
knn_model = Pipeline([
    ("scaler",MinMaxScaler()),
    ("knn",KNeighborsClassifier(n_neighbors = 5))
])
    #decision_tree modeli
decision_tree_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)
logistic_model.fit(X_train,y_train)
knn_model.fit(X_train,y_train)
decision_tree_model.fit(X_train, y_train)

logistic_val_predict = logistic_model.predict(X_val)
knn_val_predict = knn_model.predict(X_val)
decision_tree_val_predict = decision_tree_model.predict(X_val)

# 10. Validation sonuçlarına göre modelleri karşılaştırın ve seçtiğiniz modeli test verisi üzerinde değerlendirin.
# Accuracy, doğru tahminlerin toplam tahminlere oranıdır.
logistic_accuracy = accuracy_score(
    y_val, logistic_val_predict
)

knn_accuracy = accuracy_score(
    y_val, knn_val_predict
)

dec_tree_accuracy = accuracy_score(
    y_val, decision_tree_val_predict
)


print("Logistic Regression:", logistic_accuracy)
print("KNN:", knn_accuracy)
print("Decision Tree:", dec_tree_accuracy)

"""
Logistic Regression: 0.5
KNN: 0.3333333333333333
Decision Tree: 0.375


Validation sonuçlarına göre Logistic Regression modelinin diğer modellere kıyasla daha yüksek başarı gösterdiği görülmektedir.
Bu nedenle logistic regression modeli nihai değerlendirme için seçilebilir."

"""
# 11. Test seti için değerlendirme metriklerini yazdırma
y_test_pred = logistic_model.predict(X_test)



print("Confusion Matrix:",confusion_matrix(y_test, y_test_pred))
print("Accuracy:",accuracy_score(y_test, y_test_pred))
print("Precision:",precision_score(y_test, y_test_pred, zero_division=0))
print("Recall:",recall_score(y_test, y_test_pred, zero_division=0))
print("F1-score:",f1_score(y_test, y_test_pred, zero_division=0))


""""


Confusion Matrix --> Doğru ve yanlış tahminlerin dağılımı
Accuracy	     --> Genel doğruluk oranı
Precision	     --> Ayrılacak denilen müşterilerin ne kadarının gerçekten ayrıldığı
Recall	         --> Gerçekten ayrılan müşterilerin ne kadarının bulunduğu
F1-score	     --> Precision ve Recall arasındaki denge


"""

#12 Sonuçları yorumlama
"""
proje sonuçlarına bakacak olursak logistic regression modeli bu validation veri seti için  knn ve decision tree'den daha iyi performans gösterdi.
Bu sebeple eğitim modeli olarak seçtik.
Test verisi üzerinde değerlendirme yaptığımızda

Confusion Matrix: [[5 5]
 [6 4]]
Accuracy: 0.45
Precision: 0.4444444444444444
Recall: 0.4
F1-score: 0.42105263157894735

değerlerini gördük. Bu da modelin %45 oranında ayrılan müşterileri doğru tahmin ettiğini gösteriyor. 
%45 model için yüksek bir sonuç değil. Düzenlemeler yapılıp oran yükseltilmeli. 
Burada oranın düşük olmasının sebebi veri setinin rastgele oluşturmuş olması olabilir. Birbirleri ile daha fazla ilgisi olan sütunlarla birlikte
daha yüksek sonuç elde edilebilir.

"""