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

namespace SleepStressPredictor
{
    public partial class Form1 : Form
    {
        private InferenceSession _session;
        private string _inputName;
        private JsonElement _jsonMeta;
        private double _threshold;

        // Поля ввода
        private NumericUpDown numAge, numSleep, numActivity, numSystolic, numDiastolic;
        private ComboBox cmbGender, cmbOccupation, cmbBmi;
        private Button btnPredict;
        private Label lblResult;

        // Выбор модели
        private ComboBox cmbModel;

        public Form1()
        {
            InitializeComponent();
            SetupUI();
            LoadModel("v1"); // По умолчанию грузим первую модель
        }

        private void SetupUI()
        {
            this.Text = "Sleep-Stress Predictor";
            this.Size = new Size(450, 580);
            this.StartPosition = FormStartPosition.CenterScreen;
            this.Font = new Font("Segoe UI", 10);

            int y = 20;
            int labelWidth = 180;
            int inputWidth = 200;

            void AddRow(string labelText, Control inputControl)
            {
                var lbl = new Label { Text = labelText, Left = 20, Top = y + 3, Width = labelWidth };
                inputControl.Left = 200; inputControl.Top = y; inputControl.Width = inputWidth;
                this.Controls.Add(lbl);
                this.Controls.Add(inputControl);
                y += 35;
            }

            // --- Выбор модели ---
            cmbModel = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbModel.Items.AddRange(new[] { "Модель v1 (Оригинал)", "Модель v2 (Дополненная)" });
            cmbModel.SelectedIndex = 0;
            cmbModel.SelectedIndexChanged += (s, e) => {
                if (cmbModel.SelectedIndex == 0) LoadModel("v1");
                else LoadModel("v2");
            };
            AddRow("Версия модели:", cmbModel);

            // --- Поля ввода ---
            numAge = new NumericUpDown { Minimum = 18, Maximum = 80, Value = 30 };
            numSleep = new NumericUpDown { Minimum = 3, Maximum = 12, Value = 7, DecimalPlaces = 1, Increment = 0.1m };
            numActivity = new NumericUpDown { Minimum = 10, Maximum = 120, Value = 60 };
            numSystolic = new NumericUpDown { Minimum = 90, Maximum = 200, Value = 120 };
            numDiastolic = new NumericUpDown { Minimum = 60, Maximum = 140, Value = 80 };

            AddRow("Возраст:", numAge);
            AddRow("Сон (часов):", numSleep);
            AddRow("Активность (мин/день):", numActivity);
            AddRow("Давление (систолическое):", numSystolic);
            AddRow("Давление (диастолическое):", numDiastolic);

            cmbGender = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbGender.Items.AddRange(new[] { "Female", "Male" });
            cmbGender.SelectedIndex = 0;

            cmbBmi = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbBmi.Items.AddRange(new[] { "Normal", "Obese", "Overweight" });
            cmbBmi.SelectedIndex = 0;

            cmbOccupation = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbOccupation.Items.AddRange(new[] { "Accountant", "Doctor", "Engineer", "Lawyer", "Manager", "Nurse", "Sales Representative", "Salesperson", "Scientist", "Software Engineer", "Teacher" });
            cmbOccupation.SelectedIndex = 0;

            AddRow("Пол:", cmbGender);
            AddRow("Профессия:", cmbOccupation);
            AddRow("BMI:", cmbBmi);

            btnPredict = new Button { Text = "Рассчитать риск", Left = 200, Top = y + 10, Width = 200, Height = 40, BackColor = Color.LightBlue };
            btnPredict.Click += BtnPredict_Click;
            this.Controls.Add(btnPredict);

            lblResult = new Label { Text = "Ожидание...", Left = 20, Top = y + 60, Width = 400, Height = 110, Font = new Font("Segoe UI", 14, FontStyle.Bold), TextAlign = ContentAlignment.MiddleCenter };
            this.Controls.Add(lblResult);
        }

        private void LoadModel(string version)
        {
            try
            {
                string modelResName = version == "v1" ? "stress_model.onnx" : "stress_model_v2.onnx";
                string jsonResName = version == "v1" ? "feature_names.json" : "feature_names_v2.json";

                var assembly = Assembly.GetExecutingAssembly();
                string modelFull = assembly.GetManifestResourceNames()
                    .FirstOrDefault(n => n.EndsWith(modelResName, StringComparison.OrdinalIgnoreCase));
                string jsonFull = assembly.GetManifestResourceNames()
                    .FirstOrDefault(n => n.EndsWith(jsonResName, StringComparison.OrdinalIgnoreCase));

                if (modelFull == null || jsonFull == null)
                    throw new Exception("Ресурсы не найдены: " + string.Join(", ", assembly.GetManifestResourceNames()));

                using (var jsonStream = assembly.GetManifestResourceStream(jsonFull))
                using (var reader = new StreamReader(jsonStream))
                {
                    _jsonMeta = JsonDocument.Parse(reader.ReadToEnd()).RootElement;
                    _threshold = _jsonMeta.GetProperty("business_threshold").GetDouble();
                }

                using (var modelStream = assembly.GetManifestResourceStream(modelFull))
                using (var ms = new MemoryStream())
                {
                    modelStream.CopyTo(ms);
                    _session?.Dispose();
                    _session = new InferenceSession(ms.ToArray());
                    _inputName = _session.InputMetadata.Keys.First();
                }

                lblResult.Text = $"Модель {version} загружена (встроена)";
                lblResult.ForeColor = Color.Black;
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Ошибка загрузки {version}:\n{ex.Message}", "Ошибка", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void BtnPredict_Click(object sender, EventArgs e)
        {
            try
            {
                if (_session == null) throw new Exception("Модель не загружена!");
                if (cmbGender.SelectedItem == null || cmbOccupation.SelectedItem == null || cmbBmi.SelectedItem == null)
                    throw new Exception("Выберите значения во всех выпадающих списках!");

                float age = (float)numAge.Value;
                float sleep = (float)numSleep.Value;
                float activity = (float)numActivity.Value;
                float systolic = (float)numSystolic.Value;
                float diastolic = (float)numDiastolic.Value;

                string gender = cmbGender.SelectedItem.ToString();
                string occupation = cmbOccupation.SelectedItem.ToString();
                string bmi = cmbBmi.SelectedItem.ToString();

                // Динамически читаем список признаков
                var featureList = _jsonMeta.GetProperty("feature_names").EnumerateArray().Select(x => x.GetString()).ToList();
                var featureVector = new float[featureList.Count];

                // Нормализация
                float[] means = { 41.93f, 6.93f, 57.55f, 129.06f, 84.88f };
                float[] stds = { 8.46f, 0.81f, 22.31f, 7.38f, 5.95f };

                if (cmbModel.SelectedIndex == 1)
                {
                    means = new float[] { 42.5f, 7.1f, 55.0f, 128.0f, 83.0f };
                    stds = new float[] { 9.0f, 1.2f, 20.0f, 8.0f, 6.0f };
                }

                float[] rawNumeric = { age, sleep, activity, systolic, diastolic };
                string[] numNames = { "num__Age", "num__Sleep Duration", "num__Physical Activity Level", "num__Systolic", "num__Diastolic" };

                for (int i = 0; i < 5; i++)
                {
                    int idx = featureList.IndexOf(numNames[i]);
                    if (idx != -1) featureVector[idx] = (rawNumeric[i] - means[i]) / stds[i];
                }

                // One-Hot Encoding
                int idxGender = featureList.IndexOf($"cat__Gender_{gender}");
                if (idxGender != -1) featureVector[idxGender] = 1;

                int idxOcc = featureList.IndexOf($"cat__Occupation_{occupation}");
                if (idxOcc != -1) featureVector[idxOcc] = 1;

                int idxBmi = featureList.IndexOf($"cat__BMI Category_{bmi}");
                if (idxBmi != -1) featureVector[idxBmi] = 1;

                // ONNX
                var tensor = new DenseTensor<float>(featureVector, new[] { 1, featureVector.Length });
                var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };
                using var results = _session.Run(inputs);

                var outputValue = results.FirstOrDefault(r => r.Name == "probabilities");
                if (outputValue == null) throw new Exception("ONNX не вернул 'probabilities'!");

                var outputTensor = outputValue.AsTensor<float>();
                var flatArray = outputTensor.ToArray();
                float proba = flatArray.Length >= 2 ? flatArray[1] : flatArray[0];

                // Вывод
                bool isHighStress = proba >= _threshold;
                string versionName = cmbModel.SelectedIndex == 0 ? "v1" : "v2";
                lblResult.Text = $"[{versionName}] Риск: {proba:P1}\n" +
                                 $"Статус: {(isHighStress ? "ВЫСОКИЙ" : "НИЗКИЙ")}\n" +
                                 $"(Порог: {_threshold:P0})";

                lblResult.ForeColor = isHighStress ? Color.Red : Color.Green;
            }
            catch (Exception ex)
            {
                MessageBox.Show(ex.Message, "Ошибка", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }
}