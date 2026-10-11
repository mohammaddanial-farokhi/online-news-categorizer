
# 📌 News Categorization & Data Analysis Dashboard  
### A Bokeh-based Interactive IDE + ML Modeling Environment

این پروژه یک داشبورد کامل برای بررسی داده‌های خبری، تحلیل آماری، مصورسازی تعاملی و پیش‌بینی دسته‌بندی اخبار با استفاده از مدل‌های Machine Learning ارائه می‌دهد.

---

## 🏷️ Badges
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10.19-blue?logo=python" />
  <img src="https://img.shields.io/badge/Bokeh-3.8.1-FF4F00?logo=bokeh" />
  <img src="https://img.shields.io/badge/ML-LinearSVC-green?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" />
  <img src="https://img.shields.io/badge/Status-Active-success" />
</p>

---

## 🧩 Dashboard Sections

### **🔹 IDE (Interactive Data Explorer)**  
ابزار بررسی و تحلیل داده شامل:  
- نمایش ستون‌ها و ساختار دیتاست  
- شمارش Null، Duplicate، Unique values  
- نمودارهای Category1 و Category2  
- تحلیل ماه انتشار خبر  

### **🔹 Modeling Panel**  
شامل:  
- پیش‌پردازش متن فارسی با HAZM  
- ساخت ویژگی‌ها با TF-IDF و One-Hot  
- مدل Machine Learning با LinearSVC  
- رابط تعاملی پیش‌بینی دسته خبر  

---

## 📁 Dataset

فایل دیتاست باید با نام `per.csv` در پوشه اصلی پروژه قرار گیرد:

🔗 لینک دیتاست:  
https://drive.google.com/file/d/14sudEAxfjnaKprpZ1obi5-rGJF7yM-EN/view?usp=sharing

---

## 🧩 Python Version

این پروژه با نسخه زیر توسعه و تست شده است:

```
Python 3.10.19
```

پیشنهاد می‌شود دقیقاً از همین نسخه استفاده کنید.

---

# 🛠️ Installation

### 1. Clone project
```bash
git clone <repo-url>
cd <project-folder>
```

### 2. Create virtual environment
```bash
python -m venv venv
```

### 3. Activate it
**Mac/Linux:**
```bash
source venv/bin/activate
```

**Windows:**
```bash
venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 🚀 Run the Dashboard
```bash
bokeh serve --show main.py
```
صفحه وب به‌صورت خودکار باز می‌شود.

---

## 📊 Project Structure
```bash
├── main.py                    # ساخت تب‌ها و اجرای Bokeh Server
├── ide.py                     # داشبورد تحلیل و بررسی داده
├── modeling.py                # پیش‌پردازش + مدل‌سازی + UI پیش‌بینی
├── per.csv                    # دیتاست اصلی (باید اضافه شود)
├── processed_mainData.csv     # خروجی پیش‌پردازش (اتوماتیک ایجاد می‌شود)
├── *.joblib                   # مدل ذخیره شده + Encoderها
├── persianStopwords.txt
└── englishStopwords.txt
```

---

## 🧠 Modeling Overview

### 🔹 Preprocessing
- نرمال‌سازی متن (Hazm Normalizer)  
- Tokenization  
- حذف Stopwordهای فارسی و انگلیسی  
- Lemmatization  
- ترکیب Title + Body  
- استخراج ماه انتشار از تاریخ  
- حذف ردیف‌های ناقص  

### 🔹 Feature Engineering
- TF-IDF Vectorizer (با 15000 ویژگی)  
- One-Hot Encoding ماه انتشار  
- ادغام ویژگی‌ها با `scipy.hstack`  

### 🔹 Handling Imbalance
- SMOTE Oversampling (k=1)  

### 🔹 Model
- LinearSVC  
- مدل، TF-IDF و Encoderها در فایل‌های `.joblib` ذخیره شده‌اند  
- نیازی به Train دوباره نیست (مگر اینکه خودتان بخواهید)  

---

## 🖥️ IDE Panel Features
- ✔ Data Overview  
  - نمایش ستون‌ها + نوع داده  
  - تعداد کل ردیف‌ها  
  - Null count  
  - Duplicate count  
  - Unique values  

- ✔ Visualizations  
  - توزیع Category2  
  - Top-N Category1 (قابل تنظیم با Slider)  
  - نمودار ماه انتشار  
  - نمودارها کاملاً Interactive هستند (Bokeh)  

---

## 🤖 Modeling Panel Features
- ورودی عنوان خبر  
- ورودی متن کامل خبر  
- پردازش خودکار متن با Hazm  
- پیش‌بینی دسته خبر با LinearSVC  
- دکمه پاک‌سازی + نمایش نتایج  

---

## ✔ Example Workflow
1. اجرای پروژه با Bokeh  
2. بررسی داده‌ها در تب IDE  
3. ورود متن در تب Modeling  
4. مشاهده دسته‌بندی پیشنهادی مدل  

---

## 📌 Notes
- اگر قصد Train مجدد مدل را دارید، بخش آموزش در `modeling.py` کامنت شده و آماده فعال‌سازی است.  
- سرعت اجرای پروژه بالا است چون مدل‌ها و Encoderها از قبل ذخیره شده‌اند.  
- نسخه پایتون مورد استفاده: 3.10.19  

