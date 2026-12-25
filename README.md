# Intrusion Monitor

**Monitoring wielu kamer na Windows x64** z lokalnym wykrywaniem osób, analizą kolorów stroju i archiwum nagrań. Program działa z kamerami USB, strumieniami RTSP i HTTP(S) oraz plikami wideo. Analiza odbywa się na komputerze operatora.

[Uruchomienie](#pierwsze-uruchomienie) · [Dobór wydajności](#jak-działa-tryb-auto) · [Instrukcja operatora](docs/obsluga.md) · [Budowanie EXE](docs/budowanie.md) · [Testy wydajności](docs/wydajnosc.md)

![Podgląd na żywo z obrysami czterech osób, w tym dwóch przy krawędziach kadru](docs/screenshots/preview.png)

*Zrzut z aplikacji w trybie dziennym z włączoną analizą stroju. Klip powstał ze zdjęcia `bus.jpg` z pakietu Ultralytics. Procent obok identyfikatora oznacza pewność wykrycia osoby, a nie prawdopodobieństwo naruszenia.*

## Pierwsze uruchomienie

1. Uruchom **`dist/IntrusionMonitor.exe`**. Gotowy plik zawiera środowisko wykonawcze oraz modele N i S. Jeśli masz tylko kod źródłowy, zacznij od [instrukcji budowania](docs/budowanie.md).
2. W zakładce **Źródła** dodaj kamerę, strumień lub plik. Nadaj nazwę rozpoznawalną w archiwum. Opcją **Edytuj maskę** wyłącz z analizy np. chodnik za ogrodzeniem.
3. W **Ustawieniach** wybierz **Automatycznie** dla doboru modelu i FPS. Sprawdź godziny trybu nocnego, folder nagrań oraz próg alarmu. Zapisz zmiany.
4. W **Podglądzie** kliknij **Uruchom**. Sprawdź liczbę osób, częstotliwość analizy i opóźnienie. Po próbnym alarmie otwórz **Zdarzenia** i odtwórz zapisany klip.

## Co potrafi aplikacja

| Widok | Praca operatora |
|---|---|
| **Podgląd** | Siatka kamer, lista alarmów i awarii z przejściem do obrazu, obrysy sylwetek, liczniki AI i odtwarzanie nagrań. |
| **Źródła** | Wyszukiwanie po nazwie, typie i adresie, dodawanie i wyłączanie kamer, test pliku wideo, ponawianie połączenia i indywidualne maski. |
| **Zdarzenia** | Filtry daty, godziny, kamery i trybu. Podgląd zapisu oraz otwieranie klipu w odtwarzaczu. |
| **Ustawienia** | Profile, urządzenie AI, harmonogram dzień/noc, kolory stroju pobierane z obrazu i zasady zapisu. |
| **Logi** | Wyszukiwanie komunikatów, diagnoza wyboru silnika i eksport dziennika. |

Wybierz licznik alarmów, aby sprawdzić, które kamery wymagają uwagi. [Widok czterech kamer](docs/screenshots/multicam.png) i [lista ze statystykami AI](docs/screenshots/camera-list.png) pokazują cztery lokalne klipy demonstracyjne przygotowane ze zdjęć `bus.jpg` i `zidane.jpg` z pakietu Ultralytics.

| Konfiguracja źródeł | Ustawienia aplikacji |
|:---:|:---:|
| [![Źródła kamer](docs/screenshots/sources.png)](docs/screenshots/sources.png) | [![Ustawienia](docs/screenshots/settings.png)](docs/screenshots/settings.png) |

### Od wykrycia do nagrania

Przy włączonej dziennej analizie stroju program wykorzystuje maskę osoby również do rysowania obrysu w siatce, powiększeniu i nagraniach z oznaczeniami. Jeśli maska jest niedostępna, np. w nocy, zobaczysz prostokąt. Szara ramka pokazuje ostatnie położenie po chwilowej utracie osoby i nie podtrzymuje alarmu.

W dzień program może analizować osobno górną i dolną część ubrania. W nocy liczy wykryte osoby. Progi alarmu i zapisu działają niezależnie. Domyślnie po 4 sekundach potwierdzonej widoczności program zachowuje klip. Nagranie kończy się po 5 sekundach nieobecności lub zatrzymaniu monitoringu.

**Kolor stroju nie potwierdza uprawnień.** Światło, zasłonięcie sylwetki i balans bieli wpływają na wynik. Maska wyłącza obszar z analizy AI, ale pełny obraz może trafić do nagrania. [Jak pobrać próbkę stroju i sprawdzić alarmy](docs/obsluga.md#jak-dobrać-kolor-stroju).

![Archiwum zarejestrowanego zdarzenia z kamery Przystanek](docs/screenshots/events.png)

## Jak działa tryb Auto

- **Silnik AI.** Na zgodnej karcie NVIDIA aplikacja może użyć TensorRT. Przy przenoszeniu programu zachowaj folder `dist/accelerator` obok EXE, żeby korzystać z akceleracji FP32 dla jednej klatki oraz partii po 2 i 4. Bez tych plików nadal działa DirectML lub CPU. Dekodowanie obrazu ma osobny wybór.
- **Odbiór klatek.** Program porównuje zmierzone tempo odbioru z częstotliwością źródła. Gdy dekodowanie GPU nie nadąża i procesor ma zapas, może etapami przenieść część plików wideo na CPU. Dla strumieni wybiera dekoder przy otwieraniu lub po utracie połączenia. Nie rozłącza działającej kamery w celu testu.
- **Jakość analizy.** Domyślnym celem jest 10 analiz/s na kamerę. Po trwałym spadku program może wybrać lżejszy model. Na CPU i DirectML może też zmniejszyć obraz AI z 640 do 512 pikseli na bok, jeśli pomiar potwierdzi przyspieszenie. Może to zmniejszyć skuteczność dla odległych osób. Rozdzielczość nagrań i podglądu pozostaje bez zmian.
- **Powrót do wyższej jakości.** Po 15 sekundach stabilnego zapasu wydajności aplikacja ponawia wybór. W trybie ręcznym zachowuje wskazany model.

## Próba z 32 źródłami

Na komputerze z Ryzen 5 7500F i RTX 5060 Ti aplikacja użyła YOLO26N-seg 640 × 640 z TensorRT w mieszanej precyzji FP16. Każde źródło niezależnie odczytywało ten sam lokalny plik H.264 720p25. Obie próby gotowego EXE trwały po 30 sekund po 4 sekundach rozgrzewki.

| Tryb Auto | Analizy/s na kamerę | Średni podgląd | CPU w rdzeniach logicznych |
|---|---:|---:|---:|
| Podgląd | 15,87–16,63 | 23,18 kl./s | 3,09 |
| Podgląd i zapis 32 klipów | 11,33–11,53 | 18,62 kl./s | 5,35 |

Przy nagrywaniu 12 sesji H.264 działało na NVENC, a 20 na CPU. Program zapisał 32 oddzielne klipy z oznaczeniami w 12 kl./s. Test sprawdził dekodowanie każdego z nich do końca. [Jak sprawdzić używany enkoder](docs/obsluga.md#kodowanie-nagrań).

We wszystkich 32 źródłach dekodowanie działało na GPU. Przy braku zgodnego planu TensorRT aplikacja korzysta z DirectML lub CPU w FP32. Test nie obejmował sieci ani fizycznych kamer. [Porównanie precyzji i polecenia testowe](docs/wydajnosc.md).

## Przed wdrożeniem

Przetestuj docelowy komputer i wszystkie kamery równocześnie przez pełną zmianę, w tym przejście dzień/noc. Sprawdź utratę i powrót sygnału, ponowne otwarcie programu, dostęp do folderu nagrań, zajętość dysku, opóźnienie alarmu i czytelność klipów. Na oznaczonych nagraniach policz pominięte osoby i fałszywe alarmy. Ogranicz dostęp do profilu oraz nagrań. Przed dystrybucją podpisz EXE i ponownie wylicz sumę kontrolną.

Kod projektu ma [licencję MIT](LICENSE). Osobnej weryfikacji przed dystrybucją wymagają prawa do wag i składników dołączonych do programu, w tym [warunki Ultralytics dla modeli YOLO](https://www.ultralytics.com/license) i [licencja PyQt6](https://pypi.org/project/PyQt6/). Eksport do ONNX nie zmienia pochodzenia wag.
