using System.Reflection;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace SleepStressPredictor.Maui;

public partial class MainPage : ContentPage
{
    private InferenceSession? _session;
    private string? _inputName;
    private JsonElement _jsonMeta;

    public MainPage()
    {
        InitializeComponent();
        _ = LoadModelAsync();
    }

    private async Task LoadModelAsync()
    {
        try
        {
            var assembly = Assembly.GetExecutingAssembly();
            string? modelFull = assembly.GetManifestResourceNames()
                .FirstOrDefault(n => n.EndsWith("stress_model.onnx", StringComparison.OrdinalIgnoreCase));
            string? jsonFull = assembly.GetManifestResourceNames()
                .FirstOrDefault(n => n.EndsWith("feature_names.json", StringComparison.OrdinalIgnoreCase));

            if (modelFull == null || jsonFull == null)
                throw new Exception("Ресурсы не найдены: " + string.Join(", ", assembly.GetManifestResourceNames()));

            using (var jsonStream = assembly.GetManifestResourceStream(jsonFull))
            using (var reader = new StreamReader(jsonStream))
            {
                _jsonMeta = JsonDocument.Parse(await reader.ReadToEndAsync()).RootElement;
            }

            using (var modelStream = assembly.GetManifestResourceStream(modelFull))
            using (var ms = new MemoryStream())
            {
                await modelStream!.CopyToAsync(ms);
                _session?.Dispose();
                _session = new InferenceSession(ms.ToArray());
                _inputName = _session.InputMetadata.Keys.First();
            }

            ResultLabel.Text = "Модель загружена";
            ResultLabel.TextColor = Colors.Black;
        }
        catch (Exception ex)
        {
            ResultLabel.Text = $"Ошибка загрузки: {ex.Message}";
            ResultLabel.TextColor = Colors.Red;
        }
    }

    private async void OnPredictClicked(object sender, EventArgs e)
    {
        try
        {
            if (_session == null) throw new Exception("Модель не загружена!");

            // Время отхода ко сну
            int minutes = BedtimePicker.Time.Hours * 60 + BedtimePicker.Time.Minutes;
            int bedtimeMinutes = minutes >= 720 ? minutes - 1440 : minutes; // 23:10 -> -50; 00:30 -> +30
            string bedtimeStr = $"{BedtimePicker.Time.Hours:00}:{BedtimePicker.Time.Minutes:00}";

            float[] rawNumeric =
            {
                float.Parse(AgeEntry.Text),
                float.Parse(ChildrenEntry.Text),
                float.Parse(AnxietyEntry.Text),
                float.Parse(WorkHoursEntry.Text),
                float.Parse(ScreenTimeEntry.Text),
                float.Parse(WeekendExtraEntry.Text),
                float.Parse(SocialMediaEntry.Text),
                float.Parse(ScreenAfter10Entry.Text),
                float.Parse(LateNightEntry.Text),
                float.Parse(CaffeineEntry.Text),
                float.Parse(AlcoholEntry.Text),
                float.Parse(ExerciseEntry.Text),
                float.Parse(StepsEntry.Text),
                float.Parse(OutdoorEntry.Text),
                (float)bedtimeMinutes,
                float.Parse(SleepEntry.Text),
                float.Parse(SleepQualityEntry.Text)
            };

            // MEANS/STDS из Python (17 чисел)
            float[] means = { 33.354085f, 0.386111f, 0.122141f, 5.995294f, 6.266577f, 1.464542f, 147.672141f, 58.739052f, 0.471160f, 177.076389f, 3.498194f, 26.781454f, 8295.934641f, 38.300980f, -44.865850f, 7.492086f, 4.817059f };
            float[] stds  = { 10.488966f, 0.486857f, 0.327448f, 1.587728f, 1.914165f, 0.619354f, 50.596179f, 28.821669f, 0.499168f, 36.400237f, 1.217955f, 15.429982f, 1503.193181f, 3.741081f, 53.567101f, 0.416660f, 0.610104f };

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

            void SetOneHot(string prefix, string? value)
            {
                if (string.IsNullOrWhiteSpace(value)) return;
                int idx = featureList.IndexOf($"cat__{prefix}_{value}");
                if (idx != -1) featureVector[idx] = 1;
            }

            SetOneHot("gender", GenderPicker.SelectedItem?.ToString());
            SetOneHot("country", CountryPicker.SelectedItem?.ToString());
            SetOneHot("occupation", OccupationPicker.SelectedItem?.ToString());
            SetOneHot("chronotype", ChronotypePicker.SelectedItem?.ToString());
            SetOneHot("fitness_level", FitnessPicker.SelectedItem?.ToString());
            SetOneHot("avg_bedtime", bedtimeStr);

            var tensor = new DenseTensor<float>(featureVector, new[] { 1, featureVector.Length });
            var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };
            using var results = _session.Run(inputs);

            var outputValue = results.FirstOrDefault(r => r.Name == "probabilities");
            if (outputValue == null) throw new Exception("ONNX не вернул 'probabilities'!");

            var probs = outputValue.AsTensor<float>().ToArray();
            int bestIdx = Array.IndexOf(probs, probs.Max());
            string[] classes = { "Низкий (Low)", "Средний (Moderate)", "Высокий (High)" };

            ResultLabel.Text =
                $"Категория стресса: {classes[bestIdx]}\n" +
                $"Уверенность: {probs[bestIdx]:P1}\n" +
                $"Low: {probs[0]:P1} | Moderate: {probs[1]:P1} | High: {probs[2]:P1}";

            ResultLabel.TextColor = bestIdx == 2 ? Colors.Red
                                  : bestIdx == 1 ? Colors.Orange
                                  : Colors.Green;
        }
        catch (Exception ex)
        {
            await DisplayAlert("Ошибка", ex.Message, "OK");
        }
    }
}