# Screen-Stress Predictor

ML-сервис для оценки риска повышенного стресса по цифровым привычкам и образу жизни: экранное время, сон, активность, профессия, кофеин, алкоголь, хронотип, фитнес.

Полный цикл: EDA → baseline → LightGBM → многоклассовая классификация → SHAP → ONNX → десктопные приложения (WinForms для Windows, .NET MAUI для macOS).

## 🎯 О проекте

**Screen-Stress Predictor** — десктопное приложение (Windows и macOS), которое по данным об образе жизни и цифровых привычках оценивает категорию стресса (`Low` / `Moderate` / `High`) и показывает уверенность модели по каждому классу.

**Задача:** многоклассовая классификация — предсказать категорию стресса (`stress_category`) по 23 признакам (17 числовых + 6 категориальных).

**Данные:** Screen Time and Mental Health Dataset — 15300 записей, 28 признаков: возраст, пол, страна, профессия, хронотип, дети, фитнес, тревожность, рабочие часы, экранное время, соцсети, экран после 22:00, кофеин, алкоголь, активность, шаги, улица, время сна, качество сна, настроение, продуктивность, стресс.

**Отрасль:** медицина / охрана психического здоровья.

## 🧠 Гипотезы

| # | Гипотеза | Как проверяем | Зачем приложению |
|---|---|---|---|
| H1 | Цифровые привычки предсказывают стресс | F1-weighted модели > dummy | Оправдывает существование |
| H2 | Сон — главный фактор | Доля High при сне <7/≥7; топ SHAP | Рекомендация «спи ≥7 ч» |
| H3 | Экран после 22:00 повышает риск | Сравнение доли High у `late_night_screen_user` | Показ «зона риска» |
| H4 | Профессия влияет | χ², таблица «профессия × доля High» | Показ «ваша профессия в зоне риска» |
| H5 | Модель объяснима | SHAP summary + waterfall согласуются с H2–H4 | Доверие к приложению |

## 🔬 Методология

| Этап | Что сделано |
|---|---|
| EDA | Распределение классов, экранное время, сон, ночной экран, профессии, кофеин/алкоголь/активность, корреляции, дисбаланс |
| Предобработка | Удалены ID и «утечки» (`avg_mood_score`, `avg_productivity_score`, `avg_stress_level`); `Blood Pressure` → Systolic/Diastolic; унификация `BMI Category`; OneHotEncoder + StandardScaler |
| Baseline | DummyClassifier (most_frequent) + LogisticRegression |
| Модели | LightGBM (GridSearchCV, 5-fold, `class_weight='balanced'`) + RandomForest для сравнения |
| Метрики | Accuracy, F1-weighted, F1-macro |
| Интерпретация | SHAP: summary_plot для 3 классов |
| Деплой | ONNX-экспорт (`zipmap=False`), проверка расхождения sklearn vs ONNX < 1e-2 |
| Приложения | WinForms (Windows `.exe`), .NET MAUI (macOS `.dmg`) |

## 📊 Результаты

| Модель | Accuracy | F1-weighted | F1-macro |
|---|---|---|---|
| Dummy (majority) | 0.356 | 0.187 | 0.175 |
| LogReg (baseline) | 0.853 | 0.853 | 0.853 |
| LightGBM | 0.854 | 0.855 | 0.854 |
| RandomForest | 0.841 | 0.841 | 0.840 |

*Цель — F1-weighted ≥ 0.70*

## 🗂️ Структура репозитория
```
Sleep_Stress_Predictor/
├── .github/
│   └── workflows/
│       └── release.yml
├── data/
│   └── screen_time_and_mental_health.csv
├── notebooks/
│   └── screen_stress_train.ipynb
├── presentation/
│   └── Screen-Stress-Predictor.pptx
├── app_windows/                         # WinForms (.NET 9, Windows)
│   ├── app_windows.csproj
│   ├── Form1.cs
│   ├── Program.cs
│   ├── feature_names.json               # EmbeddedResource
│   └── stress_model.onnx                # EmbeddedResource
├── app_cross/                           # .NET MAUI (.NET 10, macOS)
│   ├── ScreenStressPredictor.Maui.csproj
│   ├── MainPage.xaml
│   ├── MainPage.xaml.cs
│   ├── App.xaml
│   ├── App.xaml.cs
│   ├── AppShell.xaml
│   ├── AppShell.xaml.cs
│   ├── MauiProgram.cs
│   ├── Platforms/
│   └── Resources/
│       └── Raw/
│           ├── feature_names.json       # EmbeddedResource
│           └── stress_model.onnx        # EmbeddedResource
├── .gitignore
├── README.md
└── requirements.txt
```


# 🚀 Быстрый старт

# Вариант 1 — скачать готовое приложение (рекомендуется)

Перейди в раздел **Releases** и скачай сборку под свою ОС:

| Платформа | Файл | Что делать |
|---|---|---|
| **Windows 10/11 (x64)** | `ScreenStressPredictor_x64.exe` | Скачать и запустить. .NET ставить не нужно — рантайм внутри. |
| **macOS (Apple Silicon: M1/M2/M3)** | `ScreenStressPredictor.dmg` | Открыть `.dmg`, перетащить приложение в `Applications`, запустить. |

> **Windows:** SmartScreen может показать предупреждение «Неизвестный издатель» — нажми «Подробнее» → «Выполнить в любом случае». Это нормально для неподписанного `.exe`.
>
> **macOS:** при первом запуске появится «Не удалось проверить разработчика». Открой «Системные настройки → Конфиденциальность и безопасность» → «Всё равно открыть». Либо в терминале:
> ```bash
> xattr -cr /Applications/ScreenStressPredictor.app
> ```
> Это связано с отсутствием notarization (требует Apple Developer Account).

# Вариант 2 — собрать из исходников

## 1. Обучение модели (Python)
- Открываем проект (```VS Code/Pycharm``` с плагином ```Jupyter Notebook```)
- Устанавливаем зависимости (```pip install -r requirements.txt```)
- Открываем файл notebooks\screen_stress_train.ipynb
- Выполняем код

## 2. Копирование полученных моделей (stress_model.onnx и feature_names.json) в папки графических интерфейсов (app_windows и app_cross)
#### Windows (Windows Forms)
```.\models\stress_model.onnx``` => ```.\app_windows\stress_model.onnx```

```.\models\feature_names.json``` => ```.\app_windows\feature_names.json```

#### Windows + MacOS (NET MAUI) #Кроссплатформенный вариант
```.\models\stress_model.onnx``` => ```.\app_cross\Resources\Raw\stress_model.onnx```

```.\models\feature_names.json``` => ```.\app_cross\Resources\Raw\feature_names.json```

## 3. Запуск интерфейсов (через терминал)
------------------
## 3.1 Mac OS
#### Для запуска на Mac OS потребуется установить:
1. Xcode — из App Store или с developer.apple.com.
   После установки один раз выполнить в терминале:
   ```bash
   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
   sudo xcodebuild -license accept
   ```
2. .NET 10 SDK — с https://dotnet.microsoft.com/download/dotnet/10.0 (или ```brew install --cask dotnet-sdk```).
3. Workload MAUI: ```dotnet workload install maui maccatalyst --version 10.0.302```
4. create-dmg (для упаковки в .dmg): ```brew install create-dmg```

#### Процесс запуска:
- Открываем терминал
- Переходим в папку интерфейса проекта (```cd [путь к папке проекта]\app_cross```)
- Собираем приложение (```dotnet publish -f net10.0-maccatalyst -c Release -r maccatalyst-arm64 --self-contained true -p:CreatePackage=false```)

  Собранное приложение должно появиться в ```app_cross/bin/Release/net10.0-maccatalyst/maccatalyst-arm64/ScreenStressPredictor.Maui.app```
- (Опционально) При желании можно запаковать приложение в dmg
  ```bash
  create-dmg --volname "Screen-Stress Predictor" \
  --app-drop-link 450 200 \
  "ScreenStressPredictor.dmg" \
  "app_cross/bin/Release/net10.0-maccatalyst/maccatalyst-arm64/ScreenStressPredictor.Maui.app"
  ```
- Открываем приложение

--------------------
## 3.2 Windows

# Пу-пу-пу... Описание в разработке...
