import pandas as pd
import numpy as np
from sklearn.svm import LinearSVC
import re
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import hazm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack
import os
from sklearn.preprocessing import OneHotEncoder
from collections import Counter
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RandomizedSearchCV
from joblib import dump, load
from bokeh.models import (
    TabPanel,
    TableColumn,
    DataTable,
    Div,
    Spacer,
    ColumnDataSource,
    HoverTool,
    Slider,
    TextAreaInput,
    Button,
)
from bokeh.layouts import column, row


def modeling(data):

    processed_file = "processed_mainData.csv"
    if os.path.exists(processed_file):
        print("Loading processed data from CSV...")
        mainData = pd.read_csv(processed_file)
    else:
        print("Preprocessing data and saving to CSV...")
        data = pd.read_csv("per.csv")
        mainData = pd.DataFrame()

        stemmer = hazm.Stemmer()
        lem = hazm.Lemmatizer()
        normalizer = hazm.Normalizer()

        with open("persianStopwords.txt", encoding="utf-8") as stopwords_file:
            stopwords = [line.strip() for line in stopwords_file]

        with open("englishStopwords", encoding="utf-8") as f:
            english_stopwords = [line.strip() for line in f]
        stopwords.extend(english_stopwords)

        def preprocess_text(row, stopwords, stemmer, lem, normalizer):
            title = row["Title"] if pd.notna(row["Title"]) else ""
            body = row["Body"] if pd.notna(row["Body"]) else ""
            text = title + " " + body
            if not text.strip():
                return ""
            text = normalizer.normalize(text)
            tokens = hazm.word_tokenize(text)
            filtered = [w for w in tokens if w not in stopwords]
            # stemmed = [stemmer.stem(w) for w in filtered]
            lemmatized = [lem.lemmatize(w).replace("#", " ") for w in filtered]
            # return " ".join(stemmed) + " " + " ".join(lemmatized)
            return " ".join(lemmatized)

        mainData["text"] = data.apply(preprocess_text, axis=1, args=(stopwords, stemmer, lem, normalizer))

        data["Date_clean"] = data["Date"].astype(str).str.replace('"', "").str.replace("\n", "")
        data["Date_clean"] = data["Date_clean"].apply(lambda x: re.sub(r"/+", "/", x))

        def extract_year_month(s):
            if s.startswith("138/"):
                base_year = 1380
                s = re.sub(r"^138/", "", s)
            elif s.startswith("137/"):
                base_year = 1370
                s = re.sub(r"^137/", "", s)
            else:
                return None
            parts = s.split("/")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                last_digit = int(parts[0])
                month = int(parts[1])
                year = base_year + last_digit
                if 1 <= month <= 12:
                    return f"{year:04d}-{month:02d}"
            return None

        parsed_dates = data["Date_clean"].apply(extract_year_month)
        months = [int(date.split("-")[1]) if date else np.nan for date in parsed_dates]
        mainData["months"] = pd.Series(months)

        mainData["category1"] = data["Category2"].str.replace("\n", "")
        mainData["category2"] = data["Category"].str.replace("\n", "")

        mainData = mainData.dropna(subset=["text", "months", "category1", "category2"])

        mainData.to_csv(processed_file, index=False, encoding="utf-8-sig")

    # vectorizer = TfidfVectorizer(ngram_range=(1, 4), max_features=15000, analyzer="word", sublinear_tf=True)
    # X_text = vectorizer.fit_transform(mainData["text"])
    # dump(vectorizer, "tfidf_vectorizer.joblib")
    vectorizer = load("tfidf_vectorizer.joblib")
    X_text = vectorizer.transform(mainData["text"])

    # ohe = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
    # X_months = ohe.fit_transform(mainData[["months"]])
    # dump(ohe, "months_encoder.joblib")
    ohe = load("months_encoder.joblib")
    X_months = ohe.transform(mainData[["months"]])
    X = hstack([X_text, X_months])

    # le1 = LabelEncoder()
    # y1 = le1.fit_transform(mainData["category1"])
    # dump(le1, "label_encoder_y1.joblib")
    le1 = load("label_encoder_y1.joblib")
    y1 = le1.transform(mainData["category1"])

    # le2 = LabelEncoder()
    # y2 = le2.fit_transform(mainData["category2"])
    # dump(le2, "label_encoder_y2.joblib")
    le2 = load("label_encoder_y2.joblib")
    y2 = le2.transform(mainData["category2"])

    # print(np.bincount(y1))
    # print(np.bincount(y2))

    # # start modeling
    # # model y2

    counts = Counter(y1)
    valid = {cls for cls, c in counts.items() if c >= 3}
    mask = np.isin(y1, list(valid))
    X_filt, y2_filt = X[mask], y1[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X_filt, y2_filt, test_size=0.3, random_state=42, stratify=y2_filt
    )

    # smote = SMOTE(random_state=42, k_neighbors=1)
    # X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    # dump((X_train_resampled, y_train_resampled), "train_resampled.joblib")
    X_train_resampled, y_train_resampled = load("train_resampled.joblib")

    # parametrs = {
    #     "penalty": ["l2"],
    #     "loss": ["hinge","squared_hinge"],
    #     "dual": [True,"auto"],
    #     "tol": [1e-3, 1e-4, 1e-5],
    #     "C": np.arange(1,15, 1),
    #     "multi_class": ["ovr","crammer_singer"],
    #     "fit_intercept": [True,False],
    #     "intercept_scaling": [1, 10, 100],
    #     "class_weight": ["balanced"],
    #     "random_state": [42],
    #     "max_iter": [4000, 5000, 6000],
    # }
    # grid = RandomizedSearchCV(
    #     LinearSVC(),
    #     param_distributions=parametrs,
    #     n_iter=20,
    #     scoring="f1_macro",
    #     cv=5,
    #     n_jobs=-1,
    #     verbose=10,
    # )

    # grid.fit(X_train_resampled, y_train_resampled)

    # best_model = grid.best_estimator_
    # print("Best parameters:", grid.best_params_)
    # print("Best CV score:", grid.best_score_)

    # clf = LinearSVC(
    #     C=4,
    #     class_weight="balanced",
    #     fit_intercept=False,
    #     intercept_scaling=1,
    #     dual="auto",
    #     loss="squared_hinge",
    #     max_iter=6000,
    #     multi_class="ovr",
    #     penalty="l2",
    #     tol=0.001,
    # )
    # clf.fit(X_train_resampled, y_train_resampled)
    # dump(clf, "linear_svc_model.joblib")

    clf = load("linear_svc_model.joblib")
    # y_pred = clf.predict(X_test)
    # print(classification_report(y_test, y_pred))

    title_input = TextAreaInput(
        value="",
        rows=3,
        title="عنوان خبر",
        width=800,
    )
    body_input = TextAreaInput(
        value="",
        rows=20,
        title="متن خبر",
        width=800,
        max_length=1000000,
    )
    predict_button = Button(label="پیش‌بینی", button_type="success")
    clean_button = Button(label="پاک کردن", button_type="warning")
    result_div = Div(text="<b>نتیجه:  </b> هنوز پیش‌بینی نشده", width=600)

    def do_predict():

        text = title_input.value + " " + body_input.value
        if not text.strip():
            result_div.text = "<b>نتیجه:</b> لطفاً متن وارد کنید"
            return

        normalizer = hazm.Normalizer()
        lem = hazm.Lemmatizer()
        tokens = hazm.word_tokenize(normalizer.normalize(text))
        processed = " ".join([lem.lemmatize(w).replace("#", " ") for w in tokens])

        X_text_new = vectorizer.transform([processed])

        X_months_new = ohe.transform([[1]])
        X_new = hstack([X_text_new, X_months_new])

        y_pred = clf.predict(X_new)
        category = le1.inverse_transform(y_pred)[0]

        result_div.text = f"<b>نتیجه:  </b>   <span style='color:blue'>{category}</span> "

    def do_clean():
        title_input.value = ""
        body_input.value = ""
        result_div.text = "<b>نتیجه:</b> پاک شد"

    predict_button.on_click(do_predict)
    clean_button.on_click(do_clean)

    section1 = column(title_input, body_input, clean_button, predict_button, result_div)

    tab_panel = TabPanel(child=section1, title="modeling")
    return tab_panel
