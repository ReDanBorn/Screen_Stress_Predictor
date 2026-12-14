using System.Reflection;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace SleepStressPredictor.Maui;

public partial class MainPage : ContentPage
{
    private InferenceSession _session;
    private string _inputName;
    private JsonElement _jsonMeta;
    private double _threshold;

    public MainPage()
    {
        InitializeComponent();
        LoadModelAsync("v1");
    }

    private async Task LoadModelAsync(string version)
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
                _jsonMeta = JsonDocument.Parse(await reader.ReadToEndAsync()).RootElement;
                _threshold = _jsonMeta.GetProperty("business_threshold").GetDouble();
            }

            using (var modelStream = assembly.GetManifestResourceStream(modelFull))
            using (var ms = new MemoryStream())
            {
                await modelStream.CopyToAsync(ms);
                _session?.Dispose();
                _session = new InferenceSession(ms.ToArray());
                _inputName = _session.InputMetadata.Keys.First();
            }

            ResultLabel.Text = $"Модель {version} загружена (встроена)";
            ResultLabel.TextColor = Colors.Black;
        }
        catch (Exception ex)
        {
            ResultLabel.Text = $"Ошибка загрузки: {ex.Message}";
            ResultLabel.TextColor = Colors.Red;
        }
    }

    private async void OnModelChanged(object sender, EventArgs e)
    {
        string version = ModelPicker.SelectedIndex == 0 ? "v1" : "v2";
        await LoadModelAsync(version);
    }

    private async void OnPredictClicked(object sender, EventArgs e)
    {
        try
        {
            if (_session == null)
                throw new Exception("Модель не загружена!");

            float age = float.Parse(AgeEntry.Text);
            float sleep = float.Parse(SleepEntry.Text);
            float activity = float.Parse(ActivityEntry.Text);
            float systolic = float.Parse(SystolicEntry.Text);
            float diastolic = float.Parse(DiastolicEntry.Text);

            string gender = GenderPicker.SelectedItem?.ToString() ?? "Female";
            string occupation = OccupationPicker.SelectedItem?.ToString() ?? "Accountant";
            string bmi = BmiPicker.SelectedItem?.ToString() ?? "Normal";

            var featureList = _jsonMeta.GetProperty("feature_names").EnumerateArray().Select(x => x.GetString()).ToList();
            var featureVector = new float[featureList.Count];

            float[] means = { 41.93f, 6.93f, 57.55f, 129.06f, 84.88f };
            float[] stds = { 8.46f, 0.81f, 22.31f, 7.38f, 5.95f };

            if (ModelPicker.SelectedIndex == 1)
            {
                means = new float[] { 40.595668f, 6.617198f, 58.830325f, 131.029333f, 82.565333f };
                stds = new float[] { 10.864727f, 1.450549f, 20.349299f, 11.537149f, 6.939385f };
            }

            float[] rawNumeric = { age, sleep, activity, systolic, diastolic };
            string[] numNames = { "num__Age", "num__Sleep Duration", "num__Physical Activity Level", "num__Systolic", "num__Diastolic" };

            for (int i = 0; i < 5; i++)
            {
                int idx = featureList.IndexOf(numNames[i]);
                if (idx != -1) featureVector[idx] = (rawNumeric[i] - means[i]) / stds[i];
            }

            int idxGender = featureList.IndexOf($"cat__Gender_{gender}");
            if (idxGender != -1) featureVector[idxGender] = 1;

            int idxOcc = featureList.IndexOf($"cat__Occupation_{occupation}");
            if (idxOcc != -1) featureVector[idxOcc] = 1;

            int idxBmi = featureList.IndexOf($"cat__BMI Category_{bmi}");
            if (idxBmi != -1) featureVector[idxBmi] = 1;

            var tensor = new DenseTensor<float>(featureVector, new[] { 1, featureVector.Length });
            var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };
            using var results = _session.Run(inputs);

            var outputValue = results.FirstOrDefault(r => r.Name == "probabilities");
            if (outputValue == null) throw new Exception("ONNX не вернул 'probabilities'!");

            var outputTensor = outputValue.AsTensor<float>();
            var flatArray = outputTensor.ToArray();
            float proba = flatArray.Length >= 2 ? flatArray[1] : flatArray[0];

            bool isHighStress = proba >= _threshold;
            string versionName = ModelPicker.SelectedIndex == 0 ? "v1" : "v2";
            ResultLabel.Text = $"[{versionName}] Риск: {proba:P1}\nСтатус: {(isHighStress ? "ВЫСОКИЙ" : "НИЗКИЙ")}\n(Порог: {_threshold:P0})";
            ResultLabel.TextColor = isHighStress ? Colors.Red : Colors.Green;
        }
        catch (Exception ex)
        {
            await DisplayAlert("Ошибка", ex.Message, "OK");
        }
    }
}