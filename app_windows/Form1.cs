using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Windows.Forms;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace ScreenStressPredictor
{
    public partial class Form1 : Form
    {
        private InferenceSession _session;
        private string _inputName;
        private JsonElement _jsonMeta;

        private NumericUpDown numAge, numChildren, numAnxiety, numWorkHours;
        private NumericUpDown numScreenTime, numWeekendExtra, numSocialMedia;
        private NumericUpDown numScreenAfter10, numLateNight, numCaffeine;
        private NumericUpDown numAlcohol, numExercise, numSteps, numOutdoor;
        private NumericUpDown numSleep, numSleepQuality;

        private ComboBox cmbGender, cmbCountry, cmbOccupation, cmbChronotype, cmbFitness;
        private DateTimePicker dtpBedtime;

        private Button btnPredict;
        private TextBox txtResult;

        public Form1()
        {
            InitializeComponent();
            SetupUI();
            LoadModel();
        }

        private void SetupUI()
        {
            this.Text = "Sleep-Stress Predictor";
            this.StartPosition = FormStartPosition.CenterScreen;
            this.Font = new Font("Segoe UI", 10);
            this.BackColor = Color.White;

            // Начальный размер окна (дальше пользователь может ресайзить)
            this.ClientSize = new Size(1200, 760);
            this.MinimumSize = new Size(1000, 600);

            // --- Числовые поля ---
            numAge = new NumericUpDown { Minimum = 10, Maximum = 100, Value = 30 };
            numChildren = new NumericUpDown { Minimum = 0, Maximum = 1, Value = 0 };
            numAnxiety = new NumericUpDown { Minimum = 0, Maximum = 1, Value = 0 };
            numWorkHours = new NumericUpDown { Minimum = 0, Maximum = 16, DecimalPlaces = 1, Increment = 0.1m, Value = 6 };
            numScreenTime = new NumericUpDown { Minimum = 0, Maximum = 24, DecimalPlaces = 1, Increment = 0.1m, Value = 6 };
            numWeekendExtra = new NumericUpDown { Minimum = 0, Maximum = 20, DecimalPlaces = 1, Increment = 0.1m, Value = 1.5m };
            numSocialMedia = new NumericUpDown { Minimum = 0, Maximum = 600, Value = 120 };
            numScreenAfter10 = new NumericUpDown { Minimum = 0, Maximum = 300, Value = 50 };
            numLateNight = new NumericUpDown { Minimum = 0, Maximum = 1, Value = 0 };
            numCaffeine = new NumericUpDown { Minimum = 0, Maximum = 800, Value = 150 };
            numAlcohol = new NumericUpDown { Minimum = 0, Maximum = 30, DecimalPlaces = 1, Increment = 0.1m, Value = 2 };
            numExercise = new NumericUpDown { Minimum = 0, Maximum = 200, Value = 30 };
            numSteps = new NumericUpDown { Minimum = 0, Maximum = 30000, Value = 8000 };

            numOutdoor = new NumericUpDown { Minimum = 0, Maximum = 300, Value = 40 };
            numSleep = new NumericUpDown { Minimum = 0, Maximum = 14, DecimalPlaces = 1, Increment = 0.1m, Value = 7 };
            numSleepQuality = new NumericUpDown { Minimum = 1, Maximum = 10, DecimalPlaces = 1, Increment = 0.1m, Value = 5 };

            cmbGender = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbGender.Items.AddRange(new[] { "Female", "Male", "Non-binary" });
            cmbGender.SelectedIndex = 0;

            cmbCountry = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbCountry.Items.AddRange(new[] { "Australia", "Brazil", "Canada", "Germany", "India", "United Kingdom", "United States" });
            cmbCountry.SelectedIndex = 0;

            cmbOccupation = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbOccupation.Items.AddRange(new[] { "Healthcare worker", "Office worker", "Retail worker", "Self-employed", "Software developer", "Student", "Teacher", "Unemployed" });
            cmbOccupation.SelectedIndex = 0;

            cmbChronotype = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbChronotype.Items.AddRange(new[] { "Evening type", "Intermediate", "Morning type" });
            cmbChronotype.SelectedIndex = 0;

            cmbFitness = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbFitness.Items.AddRange(new[] { "High", "Low", "Medium" });
            cmbFitness.SelectedIndex = 0;

            dtpBedtime = new DateTimePicker
            {
                Format = DateTimePickerFormat.Time,
                ShowUpDown = true,
                Value = new DateTime(2024, 1, 1, 23, 10, 0)
            };

            // Левая колонка
            int leftXLabel = 20, leftXInput = 420, leftWLabel = 390, leftWInput = 160;
            int y = 20, step = 32;

            void AddRowLeft(string label, Control input)
            {
                var lbl = new Label { Text = label, Left = leftXLabel, Top = y + 3, Width = leftWLabel };
                input.Left = leftXInput; input.Top = y; input.Width = leftWInput;
                this.Controls.Add(lbl); this.Controls.Add(input);
                y += step;
            }

            AddRowLeft("Возраст:", numAge);
            AddRowLeft("Наличие детей (0 — нет, 1 — да):", numChildren);
            AddRowLeft("Диагностирована тревожность (0 — нет, 1 — да):", numAnxiety);
            AddRowLeft("Рабочих часов в день:", numWorkHours);
            AddRowLeft("Экранное время, ч/день:", numScreenTime);
            AddRowLeft("Экранное время в выходные, ч/день:", numWeekendExtra);
            AddRowLeft("Экранное время в соц.сетях, мин/день:", numSocialMedia);
            AddRowLeft("Экранное время после 22:00, мин/день:", numScreenAfter10);
            AddRowLeft("Пользуется экраном ночью (0 — нет, 1 — да):", numLateNight);
            AddRowLeft("Кофеин, мг/день:", numCaffeine);
            AddRowLeft("Алкоголь, порций/нед. (1 порция ≈ 10 г спирта):", numAlcohol);
            AddRowLeft("Активность, мин/день:", numExercise);
            AddRowLeft("Кол-во шагов в день:", numSteps);

            // Правая колонка
            int rightXLabel = 610, rightXInput = 1010, rightWLabel = 390, rightWInput = 160;
            int ry = 20;

            void AddRowRight(string label, Control input)
            {
                var lbl = new Label { Text = label, Left = rightXLabel, Top = ry + 3, Width = rightWLabel };
                input.Left = rightXInput; input.Top = ry; input.Width = rightWInput;
                this.Controls.Add(lbl); this.Controls.Add(input);
                ry += step;
            }

            AddRowRight("Время на улице, мин/день:", numOutdoor);
            AddRowRight("Сон, ч/сутки:", numSleep);
            AddRowRight("Качество сна (1–10):", numSleepQuality);
            AddRowRight("Пол:", cmbGender);
            AddRowRight("Страна:", cmbCountry);
            AddRowRight("Профессия:", cmbOccupation);
            AddRowRight("Хронотип:", cmbChronotype);
            AddRowRight("Уровень физ. подготовленности:", cmbFitness);
            AddRowRight("Время отхода ко сну:", dtpBedtime);

            // Кнопка
            btnPredict = new Button
            {
                Text = "Рассчитать риск",
                Left = 610,
                Top = Math.Max(y, ry) + 10,
                Width = 220,
                Height = 40,
                BackColor = Color.LightBlue
            };
            btnPredict.Click += BtnPredict_Click;
            this.Controls.Add(btnPredict);

            // Окно вывода
            int resultTop = btnPredict.Top + btnPredict.Height + 15;
            var lblOut = new Label
            {
                Text = "Окно вывода расчёта",
                Left = 20,
                Top = resultTop,
                Width = 300
            };
            this.Controls.Add(lblOut);

            txtResult = new TextBox
            {
                Left = 20,
                Top = resultTop + 22,
                Width = this.ClientSize.Width - 40,
                Height = this.ClientSize.Height - (resultTop + 22) - 20,
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                Font = new Font("Segoe UI", 11, FontStyle.Bold),
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Bottom
            };
            this.Controls.Add(txtResult);

            // Автоподгонка больше не нужна — размер задан выше
        }

        private void LoadModel()
        {
            try
            {
                var assembly = Assembly.GetExecutingAssembly();
                string modelFull = assembly.GetManifestResourceNames()
                    .FirstOrDefault(n => n.EndsWith("stress_model.onnx", StringComparison.OrdinalIgnoreCase));
                string jsonFull = assembly.GetManifestResourceNames()
                    .FirstOrDefault(n => n.EndsWith("feature_names.json", StringComparison.OrdinalIgnoreCase));

                if (modelFull == null || jsonFull == null)
                    throw new Exception("Ресурсы не найдены: " + string.Join(", ", assembly.GetManifestResourceNames()));

                using (var jsonStream = assembly.GetManifestResourceStream(jsonFull))
                using (var reader = new StreamReader(jsonStream))
                {
                    _jsonMeta = JsonDocument.Parse(reader.ReadToEnd()).RootElement;
                }

                using (var modelStream = assembly.GetManifestResourceStream(modelFull))
                using (var ms = new MemoryStream())
                {
                    modelStream.CopyTo(ms);
                    _session = new InferenceSession(ms.ToArray());
                    _inputName = _session.InputMetadata.Keys.First();
                }

                txtResult.Text = "Модель загружена. Заполните поля и нажмите «Рассчитать риск».";
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Ошибка загрузки:\n{ex.Message}", "Ошибка", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void BtnPredict_Click(object sender, EventArgs e)
        {
            try
            {
                if (_session == null) throw new Exception("Модель не загружена!");

                int minutes = dtpBedtime.Value.Hour * 60 + dtpBedtime.Value.Minute;
                int bedtimeMinutes = minutes >= 720 ? minutes - 1440 : minutes;
                string bedtimeStr = dtpBedtime.Value.ToString("HH:mm");

                float[] rawNumeric =
                {
                    (float)numAge.Value,
                    (float)numChildren.Value,
                    (float)numAnxiety.Value,
                    (float)numWorkHours.Value,
                    (float)numScreenTime.Value,
                    (float)numWeekendExtra.Value,
                    (float)numSocialMedia.Value,
                    (float)numScreenAfter10.Value,
                    (float)numLateNight.Value,
                    (float)numCaffeine.Value,
                    (float)numAlcohol.Value,
                    (float)numExercise.Value,
                    (float)numSteps.Value,
                    (float)numOutdoor.Value,
                    (float)bedtimeMinutes,
                    (float)numSleep.Value,
                    (float)numSleepQuality.Value
                };

                // ⚠️ ЗАМЕНИ на реальные MEANS/STDS из Python (17 чисел)
                float[] means = { 33.354085f, 0.386111f, 0.122141f, 5.995294f, 6.266577f, 1.464542f, 147.672141f, 58.739052f, 0.471160f, 177.076389f, 3.498194f, 26.781454f, 8295.934641f, 38.300980f, -44.865850f, 7.492086f, 4.817059f };
                float[] stds = { 10.488966f, 0.486857f, 0.327448f, 1.587728f, 1.914165f, 0.619354f, 50.596179f, 28.821669f, 0.499168f, 36.400237f, 1.217955f, 15.429982f, 1503.193181f, 3.741081f, 53.567101f, 0.416660f, 0.610104f };

                string[] numNames =
                {
                    "num__age", "num__has_children", "num__diagnosed_anxiety",
                    "num__avg_work_hours", "num__avg_screen_time_hours",
                    "num__weekend_extra_screen_hours", "num__avg_social_media_minutes",
                    "num__avg_screen_after_10pm_minutes", "num__late_night_screen_user",
                    "num__avg_caffeine_mg", "num__alcohol_units_per_week",
                    "num__avg_exercise_minutes", "num__avg_daily_steps",
                    "num__avg_outdoor_minutes", "num__bedtime_minutes_from_midnight",
                    "num__avg_sleep_hours", "num__avg_sleep_quality"
                };

                var featureList = _jsonMeta.GetProperty("feature_names")
                    .EnumerateArray().Select(x => x.GetString()).ToList();
                var featureVector = new float[featureList.Count];

                for (int i = 0; i < numNames.Length; i++)
                {
                    int idx = featureList.IndexOf(numNames[i]);
                    if (idx != -1)
                        featureVector[idx] = (rawNumeric[i] - means[i]) / stds[i];
                }

                void SetOneHot(string prefix, string value)
                {
                    if (string.IsNullOrWhiteSpace(value)) return;
                    int idx = featureList.IndexOf($"cat__{prefix}_{value}");
                    if (idx != -1) featureVector[idx] = 1;
                }

                SetOneHot("gender", cmbGender.SelectedItem.ToString());
                SetOneHot("country", cmbCountry.SelectedItem.ToString());
                SetOneHot("occupation", cmbOccupation.SelectedItem.ToString());
                SetOneHot("chronotype", cmbChronotype.SelectedItem.ToString());
                SetOneHot("fitness_level", cmbFitness.SelectedItem.ToString());
                SetOneHot("avg_bedtime", bedtimeStr);

                var tensor = new DenseTensor<float>(featureVector, new[] { 1, featureVector.Length });
                var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };
                using var results = _session.Run(inputs);

                var outputValue = results.FirstOrDefault(r => r.Name == "probabilities");
                if (outputValue == null) throw new Exception("ONNX не вернул 'probabilities'!");

                var probs = outputValue.AsTensor<float>().ToArray();
                int bestIdx = Array.IndexOf(probs, probs.Max());
                string[] classes = { "Низкий (Low)", "Средний (Moderate)", "Высокий (High)" };

                txtResult.Text =
                    $"Категория стресса: {classes[bestIdx]}\r\n" +
                    $"Уверенность: {probs[bestIdx]:P1}\r\n" +
                    $"Low: {probs[0]:P1} | Moderate: {probs[1]:P1} | High: {probs[2]:P1}";
            }
            catch (Exception ex)
            {
                MessageBox.Show(ex.Message, "Ошибка", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }
}