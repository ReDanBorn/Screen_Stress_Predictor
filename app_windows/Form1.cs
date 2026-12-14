using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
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

        // Поля ввода (убрали качество сна)
        private NumericUpDown numAge, numSleep, numActivity, numSystolic, numDiastolic;
        private ComboBox cmbGender, cmbOccupation, cmbBmi;
        private Button btnPredict;
        private Label lblResult;

        public Form1()
        {
            InitializeComponent();
            SetupUI();
            LoadModel();
        }

        private void SetupUI()
        {
            this.Text = "Sleep-Stress Predictor";
            this.Size = new Size(450, 500);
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

            // Числовые поля (без качества сна)
            // Замени строки создания полей на эти:
numAge = new NumericUpDown { Minimum = 18, Maximum = 60, Value = 30 }; // В датасете нет людей старше 60
numSleep = new NumericUpDown { Minimum = 4, Maximum = 10, Value = 7, DecimalPlaces = 1, Increment = 0.1m }; // Сон от 4 до 10
numActivity = new NumericUpDown { Minimum = 30, Maximum = 90, Value = 60 }; // Активность от 30 до 90
numSystolic = new NumericUpDown { Minimum = 110, Maximum = 145, Value = 120 }; // Реальное давление
numDiastolic = new NumericUpDown { Minimum = 70, Maximum = 95, Value = 80 };

            AddRow("Возраст:", numAge);
            AddRow("Сон (часов):", numSleep);
            AddRow("Активность (мин/день):", numActivity);
            AddRow("Давление (систолическое):", numSystolic);
            AddRow("Давление (диастолическое):", numDiastolic);

            // Выпадающие списки
            cmbGender = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbGender.Items.AddRange(new[] { "Female", "Male" });

            cmbBmi = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbBmi.Items.AddRange(new[] { "Normal", "Obese", "Overweight" });

            cmbOccupation = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList };
            cmbOccupation.Items.AddRange(new[] { "Accountant", "Doctor", "Engineer", "Lawyer", "Manager", "Nurse", "Sales Representative", "Salesperson", "Scientist", "Software Engineer", "Teacher" });

            AddRow("Пол:", cmbGender);
            AddRow("Профессия:", cmbOccupation);
            AddRow("BMI:", cmbBmi);

            btnPredict = new Button { Text = "Рассчитать риск", Left = 200, Top = y + 10, Width = 200, Height = 40, BackColor = Color.LightBlue };
            btnPredict.Click += BtnPredict_Click;
            this.Controls.Add(btnPredict);

            lblResult = new Label { Text = "Ожидание...", Left = 20, Top = y + 60, Width = 400, Height = 110, Font = new Font("Segoe UI", 14, FontStyle.Bold), TextAlign = ContentAlignment.MiddleCenter };
            this.Controls.Add(lblResult);
        }

        private void LoadModel()
        {
            try
            {
                string modelPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "stress_model.onnx");
                string jsonPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "feature_names.json");

                if (!File.Exists(modelPath) || !File.Exists(jsonPath))
                    throw new FileNotFoundException($"Модель или JSON не найдены!\nИщу тут: {modelPath}");

                _session = new InferenceSession(modelPath);
                _inputName = _session.InputMetadata.Keys.First();

                string jsonString = File.ReadAllText(jsonPath);
                _jsonMeta = JsonDocument.Parse(jsonString).RootElement;
                _threshold = _jsonMeta.GetProperty("business_threshold").GetDouble();
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Критическая ошибка загрузки:\n{ex.Message}", "Ошибка", MessageBoxButtons.OK, MessageBoxIcon.Error);
                Environment.Exit(1);
            }
        }

        private void BtnPredict_Click(object sender, EventArgs e)
        {
            try
            {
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

                // 1. Получаем точный список признаков из JSON
                var featureList = _jsonMeta.GetProperty("feature_names").EnumerateArray().Select(x => x.GetString()).ToList();
                var featureVector = new float[featureList.Count]; // Размер строго по модели!

                // 2. Числовые признаки
                float[] means = { 41.932292f, 6.931771f, 57.557292f, 129.067708f, 84.885417f };
                float[] stds = { 8.469959f, 0.816293f, 22.317707f, 7.382454f, 5.952713f };
                float[] rawNumeric = { age, sleep, activity, systolic, diastolic };
                string[] numNames = { "num__Age", "num__Sleep Duration", "num__Physical Activity Level", "num__Systolic", "num__Diastolic" };

                for (int i = 0; i < 5; i++)
                {
                    int idx = featureList.IndexOf(numNames[i]);
                    if (idx != -1) featureVector[idx] = (rawNumeric[i] - means[i]) / stds[i];
                }

                // 3. Категориальные признаки (One-Hot)
                // Мы ищем в списке признаков нужное название, например "cat__Gender_Male".
                // Если нашли — ставим 1. Если не нашли (потому что это базовая категория, которую удалил OneHotEncoder) — пропускаем.

                int idxGender = featureList.IndexOf($"cat__Gender_{gender}");
                if (idxGender != -1) featureVector[idxGender] = 1;

                int idxOcc = featureList.IndexOf($"cat__Occupation_{occupation}");
                if (idxOcc != -1) featureVector[idxOcc] = 1;

                int idxBmi = featureList.IndexOf($"cat__BMI Category_{bmi}");
                if (idxBmi != -1) featureVector[idxBmi] = 1;

                // 4. Запуск ONNX
                var tensor = new DenseTensor<float>(featureVector, new[] { 1, featureVector.Length });
                var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };

                using var results = _session.Run(inputs);

                var outputValue = results.FirstOrDefault(r => r.Name == "probabilities");
                if (outputValue == null) throw new Exception("ONNX не вернул 'probabilities'!");

                var outputTensor = outputValue.AsTensor<float>();
                var flatArray = outputTensor.ToArray();
                float proba = flatArray.Length >= 2 ? flatArray[1] : flatArray[0];

                // 5. Вывод
                bool isHighStress = proba >= _threshold;
                lblResult.Text = $"Риск стресса: {proba:P1}\n" +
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