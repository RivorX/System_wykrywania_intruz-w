# Instrukcja operatora

[Wróć do README](../README.md)

## Pierwsze uruchomienie

1. Uruchom `dist/IntrusionMonitor.exe`. Aplikacja zawiera modele, środowisko Pythona i biblioteki. Automatycznie dobiera TensorRT, DirectML lub CPU. Nie wymaga instalacji CUDA ani pobierania wag przy starcie.
2. Na ekranie startowym wybierz typ źródła lub otwórz **Źródła**. Dodaj plik, adres strumienia lub wybierz **Odśwież** i dodaj wykrytą kamerę.
3. Wróć do **Podglądu** i kliknij **Uruchom**. Po ponownym otwarciu programu zapisane, włączone źródła domyślnie startują automatycznie.
4. Sprawdź obraz i liczniki. W konfiguracji zaznacz działające źródło i wybierz **Edytuj maskę**, aby wyłączyć z analizy np. fragment chodnika. Maska dotyczy wejścia modelu. Pełny obraz może trafić do nagrania.
5. Ustaw progi, godziny pracy i folder klipów w **Ustawieniach**. Wybierz **Zapisz zmiany**. Zapisane klipy znajdziesz w zakładce **Zdarzenia**.
6. Zaznacz zdarzenie i wybierz **Odtwórz nagranie**, aby przejść do odtwarzacza. **Otwórz w systemie** uruchamia zewnętrzny program.
7. W zakładce **Logi** użyj **Ctrl+F**, aby wyszukać wpis. Wyszukanie zatrzymuje automatyczne przewijanie. Zaznacz **Śledź nowe wpisy**, aby wrócić na koniec dziennika.

Skróty **Ctrl+1** do **Ctrl+5** otwierają kolejne zakładki. Poza podglądem kliknij status monitoringu u góry, aby wrócić do kamer. Po wyjściu z odtwarzacza nagranie przechodzi w pauzę. Monitoring działa dalej, jeśli został uruchomiony.

W **Zdarzeniach** aplikacja pokazuje najpierw 300 najnowszych wyników. **Pokaż starsze** rozszerza listę, a filtry przeszukują całe archiwum. W **Ustawieniach** menu **Profile** pozwala wczytać lub zapisać ustawienia i przywrócić wartości domyślne.

## Szybki przegląd wielu kamer

![Przykładowa lista kamer z liczbą osób, tempem analizy AI i opóźnieniem](screenshots/camera-list.png)

Podczas monitorowania kliknij licznik **Alarmy**, **Problemy** lub **Kamery OK** obok przełącznika opisów. Na liście najpierw zobaczysz alarmy, potem niedostępne źródła i błędy AI, kamery oczekujące oraz pozostałe obrazy. Wybierz nazwę, żeby powiększyć obraz. Lista pokazuje stan z chwili otwarcia. Otwórz ją ponownie, aby odświeżyć dane.

Przy kamerach z wynikiem podano liczbę osób, tempo AI i czas od pobrania klatki do ostatniego wyniku. Przy aktywnej analizie paczkowej jednego modelu widoczne jest też średnie wypełnienie paczek od wczytania modelu. Pełne paczki przy spadających FPS mogą oznaczać, że GPU osiągnęło granicę przepustowości.

W wąskim oknie zakładki mają ikony i podpowiedzi ze skrótami. W **Źródłach** wpisz fragment nazwy, typu lub widocznego adresu. W **Zdarzeniach** wpisz część nazwy kamery i wybierz podpowiedź, żeby zastosować filtr.

## Jakość modelu i wydajność

Do uruchomienia wystarczy jeden plik `IntrusionMonitor.exe`. Zawiera pary detekcji i segmentacji YOLO26n dla 640 × 640 i 512 × 512 oraz YOLO26s dla 640 × 640. Opcjonalne modele `yolo26m.onnx` i `yolo26m-seg.onnx` mogą znajdować się obok EXE w `models/base/`.

W **Ustawieniach → Modele i wydajność → Dobór modeli** wybierz tryb automatyczny lub ręczny. W trybie automatycznym aplikacja uruchamia monitoring na bieżącym modelu, a pomiar szybkości wykonuje w osobnym procesie. Po rozgrzewce bierze medianę trzech pomiarów każdego modelu na syntetycznej klatce. Do oceny pary przyjmuje czas wolniejszego modelu i zostawia 25% budżetu na pozostałą pracę. Jeśli mniejszy wariant przekracza budżet, pomija test większych. Wyniki pozostają w pamięci na czas sesji.

Przy ustawieniu **FPS modelu → Automatycznie** każda nowa klatka może trafić do analizy. Kolejka przechowuje tylko najnowszy oczekujący obraz z każdej kamery. Domyślne 10 analiz/s na kamerę jest celem doboru jakości. Po pięciu sekundach utrzymującego się spadku aplikacja ponownie wybiera lżejszy model. Na CPU i DirectML może zmniejszyć wejście AI do 512 × 512, jeśli pomiar potwierdzi przyspieszenie. TensorRT zachowuje plan 640 × 640. Podgląd i zapis zachowują rozdzielczość. Mniejszy obraz AI może wpłynąć na wykrywanie małych sylwetek i koloru stroju. Po 15 sekundach stabilnego zapasu wydajności aplikacja ponawia dobór jakości. Tryb ręczny zachowuje model operatora.

W siatce aplikacja rysuje ramki na obrazie dopasowanym do kafelka. Kliknij obraz, aby przejść do pełnego podglądu z opisami. Najedź na status kamery, aby sprawdzić FPS, opóźnienie i liczbę podejrzanych osób. Po ukryciu podglądu analiza i zapis nadal działają. Przy dużej liczbie kamer sprawdź również obciążenie zapisu wszystkich klipów naraz. Limit pamięci bufora dotyczy każdej kamery osobno.

## Akceleracja GPU

W **Ustawieniach → Detekcja YOLO** wybierz **GPU (DirectML) lub CPU** i zapisz zmiany. Numer GPU 0 oznacza domyślną kartę według [kolejności DXGI](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html). Na komputerze z kilkoma kartami można wskazać inny numer. Opcja **Tylko CPU** dotyczy modeli AI. Dekoder obrazu ma osobne ustawienie. Zmiana urządzenia podczas monitoringu zatrzymuje analizę na czas przeładowania modeli i zamyka bieżące klipy.

Pasek podglądu wskazuje aktywny silnik, a ustawienia podają urządzenie osobno dla detekcji i segmentacji. Przy błędzie GPU aplikacja ponawia obliczenie na CPU i zapisuje przyczynę w logach. Starsze profile zachowują ręczny limit FPS. Aby go usunąć, wybierz **FPS modelu → Automatycznie** i zapisz ustawienia.

Test wymagający działania obu modeli na GPU można uruchomić z Git Bash przez `./dist/IntrusionMonitor.exe --self-test --require-gpu`. Kod wyjścia 0 potwierdza akcelerację obu modeli, a 3 oznacza przejście przynajmniej jednego z nich na CPU. Ten sam warunek można włączyć podczas budowania przez `scripts/build_windows.py --require-gpu`.

## Jak dobrać kolor stroju

Uruchom monitoring i otwórz **Ustawienia → Kolory ubioru**. Użyj **Pobierz z kamery**, wybierz źródło i wskaż fragment tkaniny z dala od tła, skóry, odblasków i nadruków. Lupa ułatwia wskazanie miejsca. Aplikacja wybiera kolor z obszaru 5 × 5 pikseli pod kursorem i sprawdza jego otoczenie do 13 × 13 pikseli. Jeśli zgłasza mieszaną próbkę, kliknij bardziej jednolity fragment. Zatwierdź kolor, powtórz dla drugiej części stroju i zapisz zmiany. Sprawdź ustawienia na kilku osobach w typowym świetle i w cieniu oraz na osobie w podobnym stroju.

Na dużym podglądzie pierwszy procent obok etykiety oznacza pewność wykrycia osoby przez model. **G** i **D** pokazują osobno zgodność góry i dołu stroju. Kreska oznacza za mało danych. Komunikat „brak kontrastu” oznacza, że obie części mieszczą się w tolerancji, ale ich wzajemna różnica nie odpowiada dwukolorowemu wzorcowi. Przy wąskim obrazie szczegóły mogą się nie zmieścić.

Każda część stroju wymaga co najmniej 68% zgodności w środkowej części maski. Kolor musi występować w co najmniej dwóch z trzech poziomych pasów. Aplikacja ogranicza szum na ciemnych tkaninach. Mocno rozjaśnione piksele o zgodnym odcieniu mogą dodać do wyniku najwyżej około 14 punktów procentowych, o ile zwykłe dopasowanie obejmuje już większość tkaniny w przynajmniej dwóch pasach. Białe odblaski na kolorowym stroju nie dają dodatkowych punktów.

**Tolerancja koloru** zmienia zakres dopuszczalnych odcieni, nasycenia i jasności. **Minimalna liczba pikseli** obowiązuje osobno dla każdej części po odcięciu brzegów maski. Jedna para kolorów obowiązuje dla wszystkich kamer, więc różnice balansu bieli między nimi mogą pogorszyć wyniki.

## Kodowanie nagrań

Program zapisuje klipy MP4 w H.264. W **Logach** przy otwarciu klipu znajdziesz nazwę kamery i nazwę enkodera. `h264_nvenc` oznacza sprzętowe kodowanie NVIDIA. Przy braku obsługi albo wolnej sesji aplikacja otwiera `libx264` na CPU. Każda kamera zachowuje osobny plik, rozdzielczość i ustawioną częstotliwość zapisu. Nieparzyste wymiary są dopełniane powtórzeniem ostatniego wiersza lub kolumny.

W Windows przy starcie z włączonym zapisem i co najmniej ośmioma źródłami program uruchamia własny proces do rysowania oznaczeń i kodowania klipów. Wystarczy uruchomić jeden EXE. Podczas pracy archiwum pokazuje klip po zakończeniu zapisu. Przy zatrzymaniu monitoringu program czeka na zamknięcie plików.

NVENC jest oddzielnym układem od dekodera obrazu i rdzeni obliczeniowych GPU. Aplikacje nagrywające pulpit lub prowadzące transmisje mogą zajmować sesje. [NVIDIA opisuje limit 12 jednoczesnych sesji na system dla kart spoza grupy profesjonalnej „qualified”.](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvenc-application-note/) Program sprawdza dostępność podczas otwierania klipu. Po nieudanej próbie odczekuje do 10 sekund lub do zwolnienia sesji, zanim ponowi próbę dla nowego nagrania.

## Co wywołuje alarm

W trybie automatycznym noc trwa domyślnie od 22.00 do 6.00 czasu lokalnego. Nocą YOLO26n wykrywa osoby. W dzień YOLO26n-seg wyznacza sylwetki, a aplikacja analizuje kolor górnej i dolnej części ubrania. Przy wyłączonej analizie ubioru aplikacja liczy wszystkie wykryte osoby. Kolor stroju jest wskazówką dla operatora i nie potwierdza uprawnień do wejścia. Oświetlenie, zasłonięcie sylwetki i podobna odzież mogą zmienić klasyfikację.

## Co oznacza gwiazdka przy pracowniku

**Pracownik** oznacza, że w aktualnej klatce pasują obie części stroju. Po trzech kolejnych zgodnych obserwacjach tej samej osoby aplikacja zapamiętuje kolory i położenie stref stroju. Gdy przeszkoda zasłoni nogi, aplikacja sprawdza widoczną koszulkę względem wcześniejszej sylwetki. Działa to również w drugą stronę, kiedy widać tylko spodnie.

**Pracownik\*** z niebieskim obrysem oznacza, że jedna część stroju nadal pasuje, a druga została potwierdzona wcześniej. Takiej osoby aplikacja chwilowo nie wlicza do progu alarmu. W **Ustawienia → Kolory ubioru → Pamięć stroju (s)** ustaw czas od ostatniego pełnego potwierdzenia. Domyślnie wynosi 1,5 s, maksymalnie 3 s. Ustawienie 0 wyłącza pamięć. Kolejne częściowe obserwacje nie przedłużają tego czasu.

Samo ID nie wystarcza do wyciszenia alarmu. Wyraźnie inny kolor, niepewne przypisanie osoby, brak maski, pominięta detekcja lub przerwa ponad 0,6 s przerywają ciągłość potwierdzeń. Osoba widoczna od początku tylko częściowo bez potwierdzenia obu kolorów wlicza się do progu alarmu. Po całkowitym zniknięciu osoby szara ramka pokazuje tylko poprzednie położenie i nie wpływa na liczniki. Historia jest osobna dla każdej kamery i nie potwierdza tożsamości ani uprawnień osoby.

Próg alarmu i warunki archiwizacji są niezależne. Domyślnie do zapisania klipu potrzeba 4 sekund widoczności. Czas narasta między kolejnymi potwierdzeniami z różnych klatek. Zapis kończy się po 5 sekundach nieobecności lub po zatrzymaniu monitoringu. Przerwa ponad 1,5 sekundy między dodatnimi obserwacjami rozpoczyna nową serię przy ponownym wykryciu. Limit wynosi 302 zdarzenia. Wartość 0 wyłącza limit.

Bufor sprzed zdarzenia dzieli między kamery 1/32 dostępnej pamięci RAM. Co pięć sekund aplikacja odświeża budżet w zakresie 8–512 MiB łącznie, do 64 MiB na źródło. Przy małym budżecie próbki są rzadsze. Jeśli pojedyncza klatka przekracza limit, może zabraknąć obrazu sprzed alarmu. Nie zmienia to ustawionej częstotliwości zapisu po alarmie. Zapis uzupełnia krótkie przerwy powtórzeniami klatek według czasu przechwycenia. Dłuższe przerwy mogą skrócić klip. Zapewnij osobną rejestrację, jeśli potrzebujesz pełnego ciągłego zapisu.

### Diagnostyka podglądu

- „AI ...” oznacza oczekiwanie na wynik. „AI timeout” oznacza przeterminowane dane, a „AI error” błąd analizy. Aplikacja zeruje nieaktualne liczniki i ponawia analizę. Pozostałe źródła działają niezależnie.
- Wartość w ms mierzy czas od odczytu klatki przez aplikację do zakończenia analizy. Nie obejmuje opóźnienia po stronie kamery i sieci. FPS analizy uwzględnia wyniki odebrane przez aplikację.
- Zmiana trybu dzień/noc, maski lub rozdzielczości odcina wyniki i historię śledzenia z poprzedniego obrazu. Przy zapisie zmian ustawień trwający klip może zostać zamknięty według dotychczasowych reguł.

## Profil użytkownika i aktualizacja

Wersja EXE zapisuje dane w `%LOCALAPPDATA%\IntrusionMonitor\logs\app`. Uruchomienie z kodu używa `logs/app` w repozytorium. Zmienna `INTRUSION_DATA_DIR` zmienia katalog bazowy, do którego aplikacja dopisuje `logs/app`. Jeden profil może być otwarty przez jedną instancję aplikacji.

| Ścieżka w profilu | Zawartość |
| --- | --- |
| `settings/config.yaml` | Zapisane ustawienia nakładane na wartości z `config/inference.yaml` |
| `settings/sources.yaml` | Źródła i maski. Na Windows adresy strumieni chroni DPAPI bieżącego użytkownika |
| `settings/presets/` | Profile ustawień |
| `events/` | Domyślny folder klipów i indeks `events_index.json` |
| `models/` | Dodatkowe lokalne modele ONNX. Po skopiowaniu plików odśwież listę w ustawieniach |
| `logs/` | Logi eksportowane ręcznie |

Przed migracją zamknij program i wykonaj kopię profilu. Możesz przenieść stare pliki ustawień do nowego profilu. Przy starej konfiguracji z modelem `.pt` aplikacja użyje nowych ustawień modelu, inferencji i trackera. Jawne adresy strumieni zostaną zabezpieczone przy zapisie w Windows. Przenosząc profil na inne konto, przygotuj się na ponowne wprowadzenie adresów. Skontroluj ścieżki do plików, zwłaszcza jeśli były względne. Nie udostępniaj profilu ani nagrań osobom postronnym.

Przenoś klipy razem z indeksem i zachowaj ścieżki. Automatyczna retencja i czyszczenie działają wyłącznie na pozycjach indeksu wewnątrz folderu zdarzeń. Pliki bez indeksu nie są importowane automatycznie. Jeśli indeks jest uszkodzony, zabezpiecz kopię folderu przed przywróceniem indeksu z kopii zapasowej.
