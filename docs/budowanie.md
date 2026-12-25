# Budowanie i architektura

[Wróć do README](../README.md)

## Budowanie z kodu

Sprawdzone środowisko to Python 3.10.11 x64 na Windows. Polecenia poniżej są przeznaczone dla Git Bash z katalogu repozytorium. Użyj interpretera 3.10 x64 dla obu środowisk. Na komputerze budującym potrzebny jest aktualny Microsoft Visual C++ Redistributable x64.

Opcja `--dist-dir dist/Monitor-multicam` umieszcza plik EXE, jego sumę kontrolną oraz wybrane plany i modele w osobnym katalogu. Domyślną lokalizacją pozostaje `dist/`.

### Modele

Wagi i pliki wynikowe są ignorowane przez Git. Na świeżym klonie umieść zaufane pary wag N i S w `models/base/`. Do zbudowania EXE potrzebujesz detektora i segmentacji dla N 640, N 512 i S 640. Jeśli masz już sześć plików ONNX, możesz pominąć eksport. Modele M są opcjonalne.

```bash
python -m venv .venv-train
.venv-train/Scripts/python.exe -m pip install -r requirements-training.txt
.venv-train/Scripts/python.exe scripts/export_onnx.py models/base/yolo26n.pt models/base/yolo26n-seg.pt
.venv-train/Scripts/python.exe scripts/export_batch.py --compact models/base/yolo26n{,-seg}.onnx
.venv-train/Scripts/python.exe scripts/export_onnx.py models/base/yolo26s{,-seg}.pt
# Opcjonalne wejście RGB dla pojedynczej klatki w DirectML
.venv-train/Scripts/python.exe scripts/export_batch.py --batch 1 models/base/yolo26{n,s}{,-seg}.onnx
# Opcjonalnie, gdy masz obie wagi M
.venv-train/Scripts/python.exe scripts/export_onnx.py models/base/yolo26m{,-seg}.pt
```

Eksporter używa lokalnych wag. Adapter obsługuje YOLO26 end-to-end, wejście FP32 `[1, 3, 640, 640]` lub `[1, 3, 512, 512]`, klasę osoby 0 i wyjście detekcji `[1, 300, 6]` lub detekcje z dodatkowymi współczynnikami i prototypami masek. Pliki segmentacji kończą się na `-seg.onnx` lub `-seg-512.onnx`. Inne eksporty YOLO mogą mieć niezgodny układ wyjść. Uruchamiaj wyłącznie modele ze sprawdzonego źródła.

### Aplikacja i EXE

Pliki `*.b1.fp32.onnx` pozwalają przekazać do DirectML obraz RGB jako bajty. Zamiana na FP32 i normalizacja odbywają się w grafie modelu. Pliki dla N i S trafiają do EXE, jeśli istnieją podczas budowania. Przy opcji `--model-pack` skrypt kopiuje także dostępne warianty dla zewnętrznych modeli S i M. W razie braku pliku, niezgodności z wagami lub błędu wykonania aplikacja wraca do standardowego wejścia FP32. Zgodny plan TensorRT nadal ma pierwszeństwo.

Na Windows użyj czystego środowiska z pakietem `onnxruntime-directml`. Jeżeli aktualizujesz poprzednie środowisko CPU, najpierw odinstaluj z niego `onnxruntime`. Oba pakiety instalują pliki pod tą samą nazwą modułu.

```bash
python -m venv .venv-build
.venv-build/Scripts/python.exe -m pip install -r requirements-build.txt
.venv-build/Scripts/python.exe scripts/inference_app.py --self-test
PYTHONPATH=scripts .venv-build/Scripts/python.exe -m unittest discover -s tests -v
.venv-build/Scripts/python.exe scripts/build_windows.py
(cd dist && sha256sum -c IntrusionMonitor.exe.sha256)
```

Wersję z dodatkowym pakietem zbudujesz poleceniem `.venv-build/Scripts/python.exe scripts/build_windows.py --model-pack --require-gpu`. Skrypt skopiuje cztery wagi do `dist/models/base/` i sprawdzi wszystkie sześć modeli na GPU. Ponowny test gotowego wydania uruchamia `./dist/IntrusionMonitor.exe --self-test --check-model-pack --require-gpu`. Suma kontrolna EXE obejmuje tylko plik wykonywalny.

Skrypt PyInstaller tworzy jeden plik, uruchamia go z tymczasowego katalogu w trybie `--self-test` i dopiero po powodzeniu zapisuje sumę SHA-256. Autotest sprawdza okno Qt poza ekranem, przełączanie zakładek i powrót do podglądu, oba modele, kodowanie i odczyt krótkiego wideo, uruchomienie oraz zatrzymanie analizy i zapis profilu. Nie otwiera fizycznych kamer. Przy starcie wersja jednoplikowa rozpakowuje biblioteki do katalogu tymczasowego, więc na dysku potrzebne jest więcej miejsca niż rozmiar EXE.

Do uruchomienia z kodu wystarczy `requirements.txt` i modele ONNX. Polecenie `python scripts/inference_app.py --config config/inference.yaml` uruchamia GUI, a `--scan-cameras` skanuje urządzenia. Do testów w osobnym profilu użyj np. `INTRUSION_DATA_DIR="$PWD/build/test-profile" .venv-build/Scripts/python.exe scripts/inference_app.py`.

### Akceleracja wielu kamer w jednym EXE

Jeden `IntrusionMonitor.exe` obsługuje TensorRT Lean, DirectML i CPU. Dekoder obrazu jest dobierany oddzielnie. Przy zapisie i dekodowaniu na GPU część pracy, w tym przygotowanie klatek oraz kodowanie klipów, nadal wykonuje CPU.

Pliki dla partii 2, 4 i 8 obrazów współdzielą wagi z bazowym plikiem ONNX w tym samym katalogu. Po zmianie wag ponów eksport wszystkich partii. Dla 512 × 512 dostępne są partie 2 i 4. Przy 640 × 640 modele N, S i M mogą używać TensorRT FP32 dla jednej klatki, a N także dla grup po 2 i 4.

`runtime.gpu_batch_size` ustala maksymalną partię. Wartość 1 wyłącza grupowanie. Aplikacja uwzględnia liczbę kamer i dostępne pliki. Aplikacja zmniejsza partię po błędzie lub ośmiu kolejnych wolnych wywołaniach DirectML. Próg wynosi 50 ms dla grup od ośmiu obrazów i 120 ms dla mniejszych. Aktywny silnik i rozmiar partii pojawiają się w logach.

CPU może analizować równocześnie tyle obrazów, ile procesorów logicznych ma do dyspozycji proces. Każdy obraz korzysta z jednego wątku ONNX. Gdy przetwarzanie trwa zbyt długo lub zwalnia odbiór obrazu, aplikacja zmniejsza równoległość i po odciążeniu stopniowo ją przywraca.

Skrypt `scripts/build_windows.py` automatycznie włącza gotowe plany i wymaga wówczas ich sprawdzenia na komputerze budującym. Opcja `--accelerator` zgłosi błąd, jeśli brakuje planów. Do kompilacji samego modułu klasyfikacji stroju służy `scripts/build_accelerator.py --native-only`.

Plany skompilowano na RTX 5060 Ti. Jeśli środowisko lub karta nie obsłuży planu, aplikacja ponawia obliczenia przez DirectML. TensorRT jest dostępny dla GPU 0. Ustawienie innego urządzenia DirectML wyłącza tę ścieżkę. Do kompilacji użyj własnego sprzętu docelowego i zaufanych wag. Uruchom poniższe polecenia w katalogu projektu, po przygotowaniu środowisk treningowego i budowania. Kompilator MinGW-w64 g++ musi być dostępny w PATH. Pełny kompilator NVIDIA zajmuje kilka GB i pozostaje w katalogu budowania.

```bash
for n in 2 4 8; do
  .venv-train/Scripts/python.exe scripts/export_batch.py models/base/yolo26n{,-seg}.onnx --batch "$n"
done
pip_gpu=(.venv-build/Scripts/python.exe -m pip install --only-binary=:all: --no-deps --extra-index-url https://pypi.nvidia.com)
"${pip_gpu[@]}" --target build/trt tensorrt-cu12-{libs,bindings}==10.16.1.11 nvidia-cuda-runtime-cu12==12.9.79
"${pip_gpu[@]}" --target build/trtlean tensorrt-lean-cu12-{libs,bindings}==10.16.1.11 nvidia-cuda-runtime-cu12==12.9.79
.venv-build/Scripts/python.exe scripts/build_accelerator.py --precision fp16
# Opcjonalny pakiet FP32 dla małych partii. M wymaga również wag M w wersji ONNX.
.venv-train/Scripts/python.exe scripts/export_batch.py --batch 1 models/base/yolo26{n,s}{,-seg}.onnx
if [[ -f models/base/yolo26m.onnx && -f models/base/yolo26m-seg.onnx ]]; then
  .venv-train/Scripts/python.exe scripts/export_batch.py --batch 1 models/base/yolo26m{,-seg}.onnx
fi
.venv-build/Scripts/python.exe scripts/build_accelerator.py --small-batches
.venv-build/Scripts/python.exe scripts/build_windows.py --accelerator --share-weights --require-gpu --require-video-gpu
./dist/IntrusionMonitor.exe --self-test --require-batch --require-gpu --require-video-gpu
```

Przy uruchamianiu z kodu ustaw `PYTHONPATH=build/trtlean` przed poleceniem uruchamiającym aplikację. Wbudowany test `--require-batch` sprawdza natywny moduł stroju i oba modele N dla partii 8. Jeśli wydanie zawiera manifest małych partii, test sprawdza także rozmiary 1, 2 i 4.

Skrypt budowania sprawdza pliki z `build/extra-plans`, umieszcza ich sumy SHA-256 w EXE i kopiuje plany do `dist/accelerator`. Pełny pakiet N/S/M zajmuje na dysku około 380 MiB. Do wersji z modelem M dodaj `--model-pack` przy budowaniu EXE. Po zmianie wag wygeneruj ponownie pasujące grafy ONNX i plany. Aplikacja używa planu tylko dla zgodnego modelu z katalogu bazowego programu lub dołączonego pakietu. Brak pliku, niezgodność sumy albo błąd wykonania uruchamiają ścieżkę zapasową.

Rozmiar partii w logach oznacza maksymalną liczbę obrazów. Gdy kamery przesyłają klatki w różnym czasie, program może użyć mniejszego planu FP32 bez oczekiwania na resztę źródeł. W raporcie z `--benchmark` pole `batch.trt_calls_by_size` zlicza wywołania poszczególnych planów od konfiguracji modelu, łącznie z rozgrzewką.

Opcja `--share-weights` używa pakietu ONNX z `.venv-train` lub `.venv`. W katalogu roboczym budowania zapisuje grafy 512 odwołujące się do identycznych wag w modelach 640. Sprawdza zgodność odtworzonych grafów i tensorów przed pakowaniem. Oryginały w `models/base` pozostają samodzielne.

TensorRT domyślnie kompiluje silniki z mieszaną precyzją FP16 dla partii ośmiu klatek. Przetwarzanie na CPU i DirectML zachowuje FP32. Aby porównać warianty na własnej karcie, zbuduj je w oddzielnych katalogach. Poniższe polecenia wykorzystują wyłącznie lokalnie skompilowane plany. Plany TensorRT zawierają kod wykonywalny.

```bash
for p in fp32 bf16 fp16; do
  .venv-build/Scripts/python.exe scripts/build_accelerator.py --precision "$p" --output "build/candidate-$p"
done
for p in fp16 bf16; do
  .venv-build/Scripts/python.exe scripts/compare_precision.py build/candidate-fp32/yolo26n-seg.b8.fp32.plan "build/candidate-$p/yolo26n-seg.b8.$p.plan"
  .venv-build/Scripts/python.exe scripts/compare_precision.py build/candidate-fp32/yolo26n.b8.fp32.plan "build/candidate-$p/yolo26n.b8.$p.plan" --detection-only
done
```

## Architektura i trening

| Obszar | Pliki w `scripts/monitor/` |
|---|---|
| Argumenty i sprawdzenie gotowego EXE | `cli.py`, `release_check.py` |
| Odbiór obrazu i przydział dekoderów | `capture.py`, `capture_service.py`, `decoder_balance.py` |
| Kalibracja i utrzymanie jakości | `models.py`, `adaptive.py`, `model_quality.py` |
| Przydział klatek, sylwetki i strój | `worker.py`, `detection.py`, `tracking.py`, `native_uniform.py` |
| Podgląd i rysowanie | `live.py`, `rendering.py`, `preview.py`, `draw_cache.py` |
| Rejestracja i archiwum | `events_recording.py`, `events_common.py`, `events_archive.py`, `recordings.py` |
| Konfiguracja i logi | `source_config.py`, `settings.py`, `settings_models.py`, `settings_apply.py`, `diagnostics.py` |

### Odtworzenie zrzutów ekranu

```bash
.venv-build/Scripts/python.exe scripts/capture_screenshots.py --output docs/screenshots --warmup-seconds 24
```

Skrypt uruchamia rzeczywiste okno Qt poza ekranem z odizolowanym profilem. Tworzy lokalny klip z przykładu Ultralytics `bus.jpg` lub z `docs/kamera-z-maska.png`. W tabeli źródeł pokazuje samą nazwę pliku zamiast ścieżki tymczasowej. Na zrzutach z modelem M użyto opcjonalnego zestawu wag.

### Przepływ danych

- `scripts/inference_app.py` uruchamia Qt, składa okno i zarządza profilem.
- `scripts/monitor/` rozdziela widoki, konfigurację, obsługę źródeł, analizę obrazu, śledzenie, zapis zdarzeń i odtwarzanie. Kamera przekazuje najnowszą klatkę. Kolejka przechowuje najnowszą klatkę każdej kamery. Przydział preferuje źródła z mniejszą liczbą obsłużonych klatek. Przygotowanie obrazów, obliczenia GPU i uporządkowana analiza wyników mogą działać jednocześnie. Tracker przewiduje położenie na podstawie prędkości i dopasowuje ramki według IoU oraz odległości środków.
- `scripts/utils/onnx_engine.py` korzysta z TensorRT Lean, DirectML lub CPU. Podgląd ma domyślny limit 30 FPS. Faktyczna szybkość zależy od obciążenia i liczby kamer.
- `scripts/prepare_dataset.py` oraz `scripts/training.py` korzystają z osobnego środowiska treningowego. Sprawdź `config/dataset.yaml` i `config/train.yaml` przed pobieraniem danych lub rozpoczęciem treningu. Wybrane wagi z `models/weights/` można wyeksportować przez `scripts/export_onnx.py`, o ile mają obsługiwaną architekturę.

## Proces kamer w Windows

W sekcji `runtime` domyślne `isolated_capture: true` oddziela odczyt i dekodowanie od okna. Podczas monitoringu proces Qt ma wysoki priorytet, a proces kamer działa z priorytetem powyżej normalnego. Po zatrzymaniu wraca poprzedni priorytet okna.

Przy uruchomieniu zapisu na co najmniej ośmiu źródłach w Windows aplikacja tworzy proces nagrań o normalnym priorytecie. Każdy kanał komunikacji ma własny bufor obrazu w pamięci współdzielonej. Maksymalnie sześć wątków obsługuje niezależne sesje H.264. Mniejsze konfiguracje używają lokalnych wątków. Podgląd i AI zachowują swoje limity podczas spiętrzeń zapisu. Nadmiarowe próbki w kolejce pojedynczej kamery zastępuje najnowsza klatka. Archiwum przyjmuje klip po zakończeniu kodowania i zamknięciu kontenera MP4.

`video_decoder: auto` włącza dla plików i strumieni próbę sprzętowego dekodowania przez PyAV z CUDA we wspólnym kontekście, następnie z D3D11VA. W razie niepowodzenia aplikacja sprawdza jeszcze OpenCV z D3D11 i ma ścieżkę programową. Wybór zależy od sterownika, karty i formatu materiału. `video_decoder: cpu` wymusza dekodowanie programowe. Kamery USB używają swojego backendu Windows. Konwersja do BGR, rysowanie i zapis klipów nadal obciążają procesor.

Pełne klatki trafiają do pamięci współdzielonej. Siedem miejsc na źródło zajmuje około 18,5 MiB przy 720p i 41,5 MiB przy 1080p, oprócz buforów kodeka i nagrań. Proces zachowuje najnowszy obraz i może pominąć klatkę, jeśli wszystkie bufory są jeszcze używane. Do diagnostyki można ustawić `isolated_capture: false`. Test pliku EXE z wymaganą akceleracją modeli i H.264 uruchamia `./dist/IntrusionMonitor.exe --self-test --require-gpu --require-video-gpu`.
