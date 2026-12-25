# Testy wydajności

[Wróć do README](../README.md)

## Skalowanie kolejki i rozmiar paczek GPU

Monitor przekazuje do kolejki wszystkie klatki gotowe w jednym cyklu. Z każdej kamery czeka najwyżej jedna klatka. Nowsza zastępuje ją bez zmiany miejsca w kolejce. Najpierw obsługiwane są kamery z najmniejszą liczbą przydzielonych tur. Tryby dzienny i nocny mają osobne kolejki, więc w jednej paczce pracuje tylko jeden model. Kiedy GPU jest wolne, aplikacja wysyła również niepełną paczkę.

Zastąpienie klatki kosztuje średnio O(1), dodanie nowej kamery do kolejki O(log N), a pobranie B poprawnych klatek O(B log N) przy N oczekujących kamerach. Usunięcie źródła podczas edycji może kosztować O(N). Samo dekodowanie i przetwarzanie obrazów nadal wymaga pracy dla każdej kamery.

### Monitor z 7, 16 i 32 źródłami

Mediany trzech krótkich prób na wersję kodu dla każdego obciążenia. Po 3 s rozgrzewki mierzono 9 s bez zapisu, w kolejności przed/po, po/przed i przed/po. Źródła odtwarzały ten sam lokalny plik H.264 1280 × 720, 25 kl./s. Qt działało poza ekranem z dziennym YOLO26N-seg 640. P95 oznacza czas od pobrania klatki do wyniku AI. Każda kolumna ma osobną medianę.

| Źródła i silnik | Analizy/s łącznie | P95 [ms] | Rdzenie logiczne CPU | Wypełnienie paczek |
|---|---:|---:|---:|---:|
| 7, DirectML FP32 | 168,44 → 173,33 | 68,28 → 52,30 | 1,68 → 1,47 | 86,36% → 89,21% |
| 16, TensorRT z planem ×8 FP16 | 343,56 → 318,33 | 50,22 → 52,14 | 1,82 → 1,81 | 84,95% → 88,62% |
| 32, TensorRT z planem ×8 FP16 | 490,22 → 483,22 | 121,40 → 119,11 | 3,15 → 2,93 | 100% → 99,98% |

Obciążenie GPU przez inne procesy zmieniało się w trakcie prób. Dla 16 źródeł wyniki po zmianach wynosiły od 165 do 378 analiz/s. Pomiar nie potwierdza stałego wzrostu przepustowości. Dla 32 źródeł we wszystkich trzech próbach po zmianach każda kamera otrzymała co najmniej 129 wyników w 9 s. Pomiary dotyczą kolejki i wykonania AI przed końcową korektą rysowania opisów i utrzymania sesji DirectML. Nie testowano jittera ani strat pakietów RTSP.

W raporcie `scripts/benchmark_monitor.py` pole `batch_window.utilization_pct` pokazuje udział zajętych miejsc w uruchomionych paczkach z uwzględnieniem mniejszych wariantów. Wywołania zwykłego modelu poza paczką nie wchodzą do tego wskaźnika. W `ai_fairness.samples_per_source` są liczby otrzymanych wyników dla poszczególnych kamer. Wskaźnik Jaina bliski 1 oznacza równy podział przy źródłach o podobnym FPS. Warto też sprawdzać minimum, bo wszystkie kamery mogą być równie wolne.

### Pomiary poszczególnych operacji

- Wstawienie i pobranie po jednej klatce z każdej kamery, paczki po 8, mediana 7 serii bez dekodowania i AI. Dla 8 źródeł czas wzrósł z 0,012 do 0,014 ms. Dla 32 spadł z 0,065 do 0,053 ms, dla 128 z 0,431 do 0,209 ms, a dla 512 z 5,617 do 0,852 ms. Ostatnie dwa rozmiary to test samej kolejki.
- DirectML FP32, 40 naprzemiennych pomiarów po rozgrzewce. Dwie klatki zajęły medianowo 9,57 ms przy ×2 i 16,56 ms przy ×4. Dla siedmiu klatek dwie paczki ×4 zajęły 24,62 ms, a jedna ×8 zajęła 25,05 ms. Dodatkowy wariant o połowę mniejszy jest ładowany dopiero przy czwartej pasującej niepełnej paczce. Model zachowuje zweryfikowane sesje aż do zwolnienia modelu, co może zwiększyć zużycie pamięci GPU.
- Przy sześciu porównaniach klatek DirectML ×2 i ×4 liczba wykryć była zgodna, a maksymalna różnica współrzędnych wyniosła 0,00013 piksela lub mniej. TensorRT dla 5 obrazów w paczce ×8 zwrócił identyczne ramki i prototypy masek po ograniczeniu kopiowania do 5 użytych pozycji.
- W trzech syntetycznych scenach z 32 lub 64 sylwetkami natywna analiza masek zajęła o 7,4–36,3% mniej czasu. Sprawdzono dokładną zgodność wyników i masek.

Przy doborze rozmiarów wykorzystano [poradnik optymalizacji TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html) i [opis grupowania strumieni w DeepStream](https://docs.nvidia.com/deepstream/text/DS_plugin_gst-nvstreammux2). Monitor stosuje własną kolejkę bez zależności od DeepStream.

## Wcześniejsze testy monitoringu, nagrań i archiwum

Porównanie kodu źródłowego sprzed zmian kolejki z wersją po zmianach. Każde źródło odtwarzało ten sam lokalny plik H.264 1280 × 720 przy 25 kl./s. Monitor Qt pracował poza ekranem w trybie dziennym z YOLO26N-seg 640 i partiami do ośmiu klatek. Użyto `scripts/benchmark_monitor.py`, 3 s rozgrzewki i 10 s pomiaru, po dwie próby na wersję w odwróconej kolejności. Tabela pokazuje średnie z dwóch prób, w tym średnią z dwóch wartości p95. Czas liczono od odbioru klatki do przygotowania wyniku AI. Użycie CPU obejmuje także procesy kamer i zapisu.

| Obciążenie | Analizy/s łącznie | Opóźnienie p95 [ms] | Rdzenie logiczne CPU | Różne klatki podglądu/s na źródło |
|---|---:|---:|---:|---:|
| 8 źródeł, DirectML FP32, zapis H.264 NVENC | 189,05 → 198,05 | 88,69 → 66,25 | 2,27 → 2,12 | 24,93 → 24,96 |
| 16 źródeł, TensorRT FP16, bez zapisu | 313,45 → 317,66 | 63,75 → 57,99 | 1,89 → 2,05 | 24,68 → 24,85 |

Gdy GPU jest zajęte, niepełna partia pozostaje otwarta na nowsze klatki. Pełną partię można przygotować z wyprzedzeniem. Zakończenie pracy GPU budzi kolejkę także wtedy, gdy żadna kamera nie dostarczy już klatki. W obu parach DirectML poprawiła się przepustowość, ale p95 wahało się znacznie (113,14 i 64,23 ms przed zmianą, 73,64 i 58,85 ms po niej). W TensorRT zużycie CPU wzrosło o około 8%, a liczba analiz w drugiej parze spadła z 317,10 do 307,51/s. Tych krótkich prób nie należy traktować jako gwarancji wydajności na kamerach sieciowych.

Po każdej próbie z zapisem odczytano początek i koniec wszystkich ośmiu klipów. Osobno porównano po 100 identycznych klatek na CPU, w tym 50 z maską wykluczenia. Wszystkie 842 wykrycia miały zgodne ramki, pewność, ID i etykiety, a decyzje alarmowe były identyczne. W każdej klatce wystąpił alarm, więc ta próba nie mierzy częstości fałszywych alarmów. Osobne testy obejmują ubiór pracownika, zasłonięcia i brak osób.

### Czas wybranych operacji

Mediany siedmiu serii na tej samej maszynie, OpenCV z jednym wątkiem. Pomiary archiwum dotyczą przygotowania danych bez malowania tabeli. Dla podglądu z maską sprawdzono również równość pikseli, a dla odtwarzacza zgodność klatek przy 13 skokach w przód i wstecz.

| Operacja | Przed [ms] | Po [ms] |
|---|---:|---:|
| Nałożenie wielokątnej maski przed analizą, 1920 × 1080 | 12,22 | 2,38 |
| Podświetlenie tej strefy na pełnym ekranie, rozgrzana pamięć podręczna | 13,32 | 1,80 |
| Przygotowanie 12 ramek osób dla trackera | 0,062 | 0,044 |
| Lista okresów dla 5000 zdarzeń z kilku dni | 48,74 | 3,45 |
| Filtr godzinowy 22–6 dla 5000 zdarzeń | 16,53 | 8,99 |
| Przejście po 20 kolejnych pozycjach suwaka w pliku H.264 | 914,01 | 112,40 |

Przy zapełnieniu bufora odczyt pliku czeka na zwolnienie miejsca. Dla źródła na żywo priorytet ma aktualna klatka. Zamykanie klipu w tle czeka na zapis kolejki danego zdarzenia. W razie przeciążenia kodera nadal działa mechanizm zastępowania oczekujących próbek. Automatyczny zapis oddzielnie sprawdza zmiany źródeł i ustawień, a ręczne zapisanie źródeł wymusza zapis obu plików. Tryb Auto odrzuca zdezaktualizowaną propozycję przejścia na model 512 po uruchomieniu TensorRT. Progi alarmów i kolory stroju pozostały bez zmian.

W osobnej próbie trybu Auto na dwóch strumieniach DirectML, z 2 s rozgrzewki i 24 s pomiaru, monitor wybrał YOLO26M-seg 640. W całym oknie, łącznie z kalibracją i przełączeniem, uzyskał 20,00 i 19,92 analizy/s. Po pomiarach wielokamerowych dodano też wyjątek od ograniczenia odświeżania podglądu. Pojawienie się i zniknięcie alarmu aktualizuje widoczny kafelek nawet wtedy, gdy wynik nadejdzie w ciągu 40 ms od wyświetlenia ostatniej klatki. Test tej sytuacji symuluje kamerę, która przestała dostarczać obraz.

## Śledzenie osób przy częściowym zasłonięciu

Lokalne porównanie przed zmianą i po niej obejmuje samą funkcję `IoUTracker.update`. Generowanie danych, detekcja YOLO i analiza kolorów są poza pomiarem czasu. Każda sekwencja ma 300 klatek, zmienną kolejność detekcji, mijanie się osób, ucięte sylwetki i przerwy w wykrywaniu. Po jednej rozgrzewce wykonano pięć powtórzeń. Zmiany ID policzono dla jednej sekwencji ze znanymi trajektoriami.

| Osoby w scenie | Średni czas na klatkę [ms] | Zmiany ID | W tym po przerwie |
|---:|---:|---:|---:|
| 1 | 0,0517 → 0,0070 | 0 → 0 | 0 → 0 |
| 4 | 0,0886 → 0,0199 | 8 → 8 | 1 → 1 |
| 16 | 0,2135 → 0,0809 | 12 → 10 | 3 → 3 |
| 32 | 0,4195 → 0,2650 | 42 → 24 | 13 → 6 |

Test uruchamia polecenie `.venv-build/Scripts/python.exe scripts/benchmark_tracking.py --frames 300 --warmup 1 --repeats 5`. Opcja `--baseline` przyjmuje ścieżkę do zaufanej wcześniejszej kopii pliku `tracking.py`. Przy idealnie nakładających się ramkach geometrii brakuje informacji do rozróżnienia osób. Takie przypadki są uwzględnione w liczbie zmian ID.

Na lokalnym nagraniu H.264 720p25 o długości 45 s przeanalizowano co piątą klatkę modelem YOLO26n-seg przy progu 0,35. Obie wersje trackera otrzymały te same 1988 detekcji z 225 klatek. Mediana średniego czasu aktualizacji z pięciu przebiegów spadła z 0,166 do 0,063 ms. Dla 1726 par ramek o IoU co najmniej 0,65, bez innego kandydata z IoU powyżej 0,45 po obu stronach, ID zmieniło się 85 razy przed zmianą i 3 razy po niej. Łączna liczba nadanych ID wzrosła z 25 do 35, w tym jednoklatkowych z 1 do 8. Nagranie nie ma ręcznych oznaczeń osób, więc te liczby opisują ciągłość przestrzenną. Nie wyznaczają skuteczności rozpoznawania pracowników.

## Co obciąża CPU podczas monitoringu

W trybie dziennym procesor obsługuje m.in. odbiór obrazu, skalowanie, śledzenie osób, klasyfikację stroju, podgląd i przygotowanie nagrań. Sprzętowe dekodowanie i inferencja na GPU nie eliminują tych kosztów. Przy braku sprzętowego kodeka albo wolnej sesji NVENC dochodzi też programowe kodowanie H.264.

Monitor przekazuje gotowe klatki do analizy przed rysowaniem siatki. Nie czeka na kolejne kamery, żeby wypełnić partię. Kafelki i enkodery wykorzystują ponownie bufory obrazu. Jeżeli kodek wciąż korzysta z poprzedniej klatki, dostaje osobny bufor. Częstotliwość analizy, rozdzielczość i progi alarmów pozostają bez zmian.

TensorRT używa pamięci przypiętej dla wejścia RGB. Przy braku takiej pamięci aplikacja korzysta ze zwykłego bufora. Wątek czekający na wynik usypia do zakończenia kopiowania. Obie techniki opisuje [przewodnik wydajności TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html). W DirectML opcjonalny graf dla jednej klatki przyjmuje dane uint8. Dla obrazu 640 × 640 rozmiar wejścia spada z 4 915 200 do 1 228 800 bajtów. Warianty FP32 i sposób ich pakowania opisuje [instrukcja budowania](budowanie.md).

### Pomiar CPU po zmianie buforów i kolejności pracy

Porównanie dwóch kopii kodu uruchomionych z Pythona na Windows, na RTX 5060 Ti. W każdej parze obie wersje miały ten sam klasyfikator stroju, śledzenie i modele. Pomiary wykonano po kolei, po 5 s rozgrzewki i 12 s pomiaru. Każde źródło czytało ten sam lokalny plik H.264 720p25. Podgląd Qt działał poza ekranem. Model dzienny to YOLO26N-seg 640 × 640. CPU oznacza sumę czasu procesora procesów aplikacji podzieloną przez czas pomiaru, wyrażoną w rdzeniach logicznych. Kolumny pokazują wyniki przed zmianami i po nich.

| Źródła i tryb | CPU [rdzenie] | Analizy/s łącznie | Różne klatki podglądu/s na źródło | Opóźnienie wyniku p95 [ms] |
|---|---:|---:|---:|---:|
| 1, DirectML FP32 | 0,50 → 0,46 | 25 → 25 | 25 → 25 | 32,03 → 29,11 |
| 1, TensorRT FP32 | 0,34 → 0,29 | 25 → 25 | 25 → 25 | 28,07 → 28,56 |
| 4, TensorRT FP32 | 0,80 → 0,76 | 99,33 → 99,92 | 24,98 → 25,00 | 35,55 → 36,54 |
| 4, TensorRT FP32 i zapis | 1,10 → 0,99 | 81,33 → 89,42 | 23,31 → 23,44 | 45,43 → 37,84 |
| 32, TensorRT FP16 | 2,87 → 2,86 | 406,25 → 412,88 | 17,05 → 18,61 | 202,50 → 190,25 |

Przy 32 źródłach różnica CPU jest pomijalna. Sam proces kamer zużywał po zmianie 1,05 rdzenia. Przy czterech źródłach z zapisem liczba wywołań TensorRT dla pojedynczej klatki spadła z 931 do 139, a dla partii czterech wzrosła z 7 do 242, łącznie z rozgrzewką. Obie wersje zapisały po cztery czytelne klipy H.264 przez NVENC. Długości zdarzeń różniły się, najkrótszy klip miał odpowiednio 4,17 i 12,83 s. To nie jest pomiar samego kodera. We wcześniejszej próbie z zapisem liczba analiz spadła z 93,50 do 85,67/s mimo niższego użycia CPU. Obciążenie komputera i synchronizacja źródeł zmieniały się w trakcie prób. Pojedyncze pomiary nie gwarantują takiej samej zmiany na innych komputerach.

### Kontrola zgodności po zmianie buforów

Na RTX 5060 Ti porównano po 64 obrazy w pięciu wariantach YOLO26N przy progu 0,27. DirectML pracował z detektorem i segmentacją pojedynczych klatek, a TensorRT z segmentacją dla partii 1, 4 i 8. Próbka obejmowała 60 klatek lokalnego filmu H.264, dwa zdjęcia i dwa jednolite tła. Porównanie objęło 2907 wykryć łącznie, w tym 2308 z segmentacją. W odpowiadających sobie wywołaniach nie stwierdzono żadnych różnic w tablicach detekcji i maskach, etykietach stroju ani decyzjach o alarmie na klatce. Próba nie mierzy skuteczności względem ręcznych oznaczeń ani ciągłości śledzenia na kamerach sieciowych.

## Małe partie TensorRT FP32 na RTX 5060 Ti

Porównałem poprzedni i nowy EXE na tym samym komputerze. Każde źródło odczytywało plik H.264 1280 × 720 przy 25 kl./s. Okno Qt działało poza ekranem. Każda próba obejmowała 8 s rozgrzewki i 16 s pomiaru. W trybie dziennym oba programy korzystały z YOLO26N-seg 640 × 640, FP32 i progu 0,27. Starsza wersja używała DirectML. Nowa dobierała plan TensorRT do liczby klatek gotowych do analizy.

| Cztery źródła | CPU [rdzenie logiczne] | GPU 3D [%] | Analizy/s łącznie | Różne klatki podglądu/s na źródło | Opóźnienie p95 [ms] |
|---|---:|---:|---:|---:|---:|
| Podgląd przed zmianą | 1,02 | 33,13 | 100,00 | 25,00 | 38,72 |
| Podgląd po zmianie | 0,53 | 18,80 | 100,00 | 24,94 | 32,02 |
| Podgląd i zapis przed zmianą | 1,18 | 33,78 | 99,12 | 25,00 | 42,37 |
| Podgląd i zapis po zmianie | 0,73 | 20,53 | 100,00 | 25,00 | 33,26 |

Przy podglądzie zużycie CPU spadło o 48%, a aktywność silnika GPU 3D o 43%. Przy nagrywaniu spadki wyniosły odpowiednio 38% i 39%. Obie wersje zapisały po cztery klipy H.264 z oznaczeniami przez NVENC. Każdy udało się zdekodować do końca. Najkrótszy miał 289 klatek przy 12 kl./s.

CPU to suma czasu procesora procesów aplikacji podzielona przez czas pomiaru. GPU 3D to średnia z 10 sekundowych odczytów licznika Windows `GPU Engine` dla silnika 3D tych procesów. Silnik kopiowania przy podglądzie wzrósł z 1,19% do 4,63%, a przy zapisie z 2,59% do 5,96%. Silniki GPU mogą pracować równocześnie. Wyniki nie określają poboru energii ani całkowitego obciążenia karty. Pojedyncze próby zależą od obciążenia komputera i synchronizacji źródeł.

### Jedno i 32 źródła

W tych samych warunkach sprawdziłem także jedną kamerę oraz 32 niezależne odczyty pliku. Dla jednej kamery tryb Auto wybrał w obu wersjach model M z dodatkowego zestawu wag. W pozostałych próbach model N był ustawiony ręcznie.

| Źródła i model | CPU przed → po [rdzenie] | GPU 3D przed → po [%] | Analizy/s łącznie przed → po | Podgląd na źródło przed → po [kl./s] | Opóźnienie p95 przed → po [ms] |
|---|---:|---:|---:|---:|---:|
| 1, N FP32 | 0,32 → 0,21 | 6,76 → 5,01 | 23,75 → 25,00 | 23,81 → 25,00 | 46,90 → 20,23 |
| 1, Auto M FP32 | 0,51 → 0,21 | 26,00 → 21,13 | 22,94 → 25,00 | 23,00 → 25,00 | 55,49 → 30,85 |
| 32, N FP16 | 3,13 → 3,09 | 27,85 → 27,72 | 573,00 → 564,56 | 24,26 → 23,59 | 108,89 → 110,89 |

Przy jednej kamerze zużycie CPU spadło o 34% dla N i 59% dla M. Przy 32 źródłach różnica CPU wyniosła tylko 1,3%, a liczba analiz spadła o 1,5%. Obie wersje korzystały już z TensorRT FP16 dla partii ośmiu klatek. W nowej wersji na 1706 wywołań takiego planu przypadły tylko trzy wywołania mniejszych planów, wliczając rozgrzewkę. Ten test nie potwierdza oszczędności 30% przy 32 źródłach.

### Kontrola jakości

Na 64 obrazach porównałem po pięć wariantów detektora i segmentacji w DirectML i TensorRT FP32. Modele N, S i M pracowały pojedynczo, a N także w partiach 2 i 4. Próbka obejmowała 60 klatek filmu, dwa zdjęcia i dwa jednolite tła. Przy dopasowaniu ramek z IoU co najmniej 0,5 obie wersje dały 6295 dopasowanych wykryć łącznie, bez dodatkowych ani brakujących osób. Wszystkie porównania liczby osób, klasyfikacji stroju i decyzji alarmowej na klatce były zgodne. Najniższe średnie IoU masek spośród pięciu wariantów wyniosło 0,9999978. Wyniki zmiennoprzecinkowe nie są identyczne bitowo. Test sprawdza zgodność z poprzednim silnikiem na tej próbce. Nie mierzy skuteczności na ręcznie oznaczonych nagraniach ani na kamerach RTSP.

Do powtórzenia obydwu prób uruchom w Git Bash poniższe polecenia dla każdej wersji EXE z osobnymi nazwami plików raportów. Liczniki GPU zbierano oddzielnie od raportu aplikacji.

```bash
args=(--benchmark --sources 4 --mode day --warmup 8 --seconds 16 --input build/camera-h264.mp4)
./dist/IntrusionMonitor.exe "${args[@]}" --report build/preview-fp32.json
./dist/IntrusionMonitor.exe "${args[@]}" --record --report build/record-fp32.json
```

## Nagrywanie H.264 na 32 kamerach

Test gotowego EXE na Ryzen 5 7500F i RTX 5060 Ti ze sterownikiem 621.40. Każda próba to 4 s rozgrzewki i 30 s pomiaru, 32 odczyty tego samego lokalnego pliku H.264 720p25, tryb dzienny, YOLO26N-seg 640 × 640, TensorRT FP16, partie po 8 obrazów. Qt działało poza ekranem. Wszystkie dekodery wejściowe działały na GPU.

| Pomiar | Podgląd | Podgląd i zapis z oznaczeniami |
|---|---:|---:|
| Analizy/s na kamerę | 15,87–16,63 | 11,33–11,53 |
| Analizy/s łącznie | 526,43 | 367,18 |
| Różne klatki podglądu/s, średnio | 23,18 | 18,62 |
| Opóźnienie przechwycenie → wynik p95 | 141,11 ms | 198,57 ms |
| CPU procesu okna i AI, rdzenie logiczne | 1,98 | 2,01 |
| CPU procesu kamer | 1,12 | 1,22 |
| CPU procesu zapisu | 0 | 2,12 |
| CPU razem | 3,09 | 5,35 |

Podczas zapisu działało 12 sesji NVENC i 20 sesji libx264. Wszystkie 32 pliki MP4 przeszły dekodowanie do końca. Najkrótszy klip miał 384 klatki i 32 sekundy, w tym materiał sprzed pomiaru. Wystąpiły dwa ostrzeżenia o zaległościach zapisu. Klipy mogą zawierać powtórzenia klatek. Ustawione 12 kl./s zapisu nie gwarantuje 12 różnych obrazów na sekundę.

W tej serii nagrywanie wiązało się ze spadkiem łącznej liczby analiz o 30% i płynności podglądu o 20%. W tle zmieniało się obciążenie komputera. Liczby opisują dwie kolejne próby i nie izolują samego kosztu kodeka. Wcześniejsze wyniki poniżej pochodzą z innych wersji programu lub innych warunków.

## Precyzja TensorRT na RTX 5060 Ti

Porównanie YOLO26N przy 640 × 640 z partią ośmiu klatek. Mediany obejmują po 40 wywołań rozgrzanego silnika z transferem danych. W tym pomiarze obraz był już przygotowany. TensorRT może pozostawić część warstw w FP32. Przy BF16 konieczne było wymuszenie FP32 w warstwie powiększającej prototypy masek.

| Wariant | Segmentacja / partia | Detekcja / partia | Wykrycia segmentacji | Wykrycia detekcji | Średnie IoU masek względem FP32 |
|---|---:|---:|---:|---:|---:|
| FP32, pomiar odniesienia dla FP16 | 11,96 ms | 7,50 ms | 84 | 90 | 1,000 |
| FP16 | 5,99 ms | 3,36 ms | 84 | 90 | 0,995 |
| BF16 | 7,38 ms | 4,18 ms | 86 | 89 | 0,983 |

Próbka obejmuje zdjęcie autobusu, obraz z dokumentacji i osiem klatek z lokalnego filmu. Próg pewności wyniósł 0,27 dla klasy osoby. Dopasowanie wymagało IoU ramek co najmniej 0,5. IoU masek uśredniono po klatkach dla dopasowanych osób. FP16 zachowało wszystkie dopasowania w tej próbce. To test zgodności z FP32, bez ręcznie oznaczonej prawdy referencyjnej. [Jak powtórzyć porównanie](budowanie.md).

### Gotowy EXE z FP16 i obrysami

W próbie 45 s z nagrywaniem 32 odczytów pliku H.264 720p25 na RTX 5060 Ti i Ryzen 5 7500F każda kamera osiągnęła 13,35–13,48 analizy/s. Zmierzono 430,34 analizy/s łącznie, średnio 23,12 różnych klatek podglądu/s, opóźnienie p95 138,83 ms i użycie 5,45 rdzenia logicznego. Odczytano pierwsze klatki wszystkich 32 zapisów. Auto pozostało przy wejściu 640 × 640 i 32 dekoderach GPU.

Wcześniejsza próba FP16 przed zmianami w rysowaniu dała 10,37–10,64 analizy/s i 16,27 kl./s podglądu. Obciążenie całego komputera może istotnie wpłynąć na wynik. Czasy samego silnika nie uwzględniają dekodowania, przygotowania obrazu, śledzenia, rysowania ani kodowania klipów.

## Podgląd z obrysami sylwetek w FP32

Pomiar gotowego EXE na Ryzen 5 7500F i RTX 5060 Ti. Włączono analizę stroju i zapis z oznaczeniami. Uruchomiono 32 niezależne odczyty tego samego lokalnego klipu H.264 720p25, z czterema sekundami rozgrzewki. Auto użyło YOLO26N-seg 640 × 640, TensorRT FP32 i partii po 8 obrazów. Wszystkie 32 dekodery pozostały na GPU.

| Czas | AI na źródło [kl./s] | Różne klatki podglądu średnio [kl./s] | Opóźnienie p95 [ms] | CPU [rdzenie logiczne] | Odczytane klipy |
|---|---:|---:|---:|---:|---:|
| 20 s | 11,58–11,98 | 17,88 | 187,55 | 5,24 | 32/32 |
| 45 s | 11,13–11,36 | 17,15 | 192,76 | 5,22 | 32/32 |

W obu próbach odczytano pierwszą klatkę każdego zapisu. Podgląd był wolniejszy niż w poprzedniej próbie z zapisem i podziałem dekoderów między GPU i CPU. Zmieniło się też obciążenie dekoderów, więc ta różnica nie mierzy samego kosztu obrysów. Test nie obejmował sieci RTSP ani fizycznego wyświetlania okna Qt.

## Automatyczny podział dekodowania

Test porównuje gotowe EXE na Ryzen 5 7500F i RTX 5060 Ti. Każda próba to 32 niezależne odczyty lokalnego pliku H.264 720p25 w trybie dziennym z analizą stroju, cztery sekundy rozgrzewki i 20 sekund pomiaru. Okno Qt pracowało poza ekranem. Model w każdej próbie pozostał na 640 × 640 w FP32. Wyniki dotyczą tych uruchomień, a obciążenie komputera przez inne programy może je zmienić.

| Próba | GPU / CPU przy dekodowaniu | Najwolniejsza kamera AI [kl./s] | Łącznie AI [kl./s] | Podgląd średnio [kl./s] | Opóźnienie p95 [ms] | CPU [rdzenie] |
|---|---:|---:|---:|---:|---:|---:|
| Poprzedni EXE | 32 / 0 | 14,45 | 479,35 | 15,87 | 153,95 | 2,05 |
| Nowy EXE | 24 / 8 | 16,55 | 534,90 | 24,01 | 125,42 | 2,72 |
| Poprzedni EXE z zapisem | 32 / 0 | 14,25 | 473,30 | 15,43 | 153,97 | 4,41 |
| Nowy EXE z zapisem | 21 / 11 | 16,00 | 519,55 | 22,65 | 129,49 | 5,37 |

Podział dekoderów podano na koniec pomiaru. W obu testach zapisu udało się odczytać pierwszą klatkę wszystkich 32 klipów. W oddzielnej próbie z dwiema kamerami i dwoma procesorami logicznymi, bez akceleracji, Auto wybrało 512 × 512. Przez 22 sekundy zmierzono 6,27–6,36 analizy/s na źródło i średnio 21,09 kl./s podglądu.

Podstaw własny plik i nowe nazwy raportów. W Windows uruchom w Git Bash z katalogu projektu.

```bash
args=(--benchmark --sources 32 --seconds 20 --warmup 4 --mode day --auto-quality --input build/camera-h264.mp4 --min-ai-fps 10)
./dist/IntrusionMonitor.exe "${args[@]}" --report build/preview-32.json
./dist/IntrusionMonitor.exe "${args[@]}" --record --report build/record-32.json
```

Co 1,5 sekundy aplikacja porównuje liczbę odebranych klatek z oczekiwanym tempem. Dwa kolejne pomiary z medianą poniżej 90% i co najmniej 25% wolnego czasu CPU pozwalają przenieść część wolnych dekoderów plików na CPU. Program sprawdza pozycję i rozmiar następnej klatki przed zamknięciem starego dekodera. Po udanym przełączeniu plik pozostaje na CPU do ponownego otwarcia. W przypadku RTSP zmiana dotyczy tylko nowych lub wznawianych połączeń.

## Pomiar obciążenia

Po dwóch awariach dekodera sprzętowego przed odczytaniem 30 klatek kolejne próby połączenia z daną kamerą przez 120 sekund korzystają z CPU. Działające źródła zachowują swój dekoder.

W Windows opcja `--cpu-limit 2` ogranicza test do dwóch procesorów logicznych. Pozwala sprawdzić zachowanie przy ograniczonych zasobach na bieżącym komputerze. Wydajność starszego procesora, sterowniki i obsługę instrukcji trzeba zweryfikować na docelowej maszynie.

```bash
./dist/IntrusionMonitor.exe --benchmark --cpu --decoder cpu --cpu-limit 2 --sources 2 --input build/camera-h264.mp4 --report build/test-cpu.json
./dist/IntrusionMonitor.exe --benchmark --directml-only --decoder cpu --sources 8 --input build/camera-h264.mp4 --report build/test-dml.json
```

Z katalogu projektu uruchom w Git Bash poniższe polecenia. Test tworzy profil tymczasowy i niezależne dekodery MJPG 1280 × 720 przy 25 FPS. Wejście to powtarzany obraz z `docs/kamera-z-maska.png`. Pomiar po dwóch sekundach rozgrzewki obejmuje okno Qt poza ekranem, dekodowanie, analizę i przygotowanie podglądu. Dla porównywalności model jest domyślnie ustawiony ręcznie na N. Opcja `--auto-quality` testuje adaptację w trakcie pracy. Raport zawiera końcowy model, rozmiar wejścia oraz stan zapisu. Flaga `--record` włącza nagrywanie z opisami przy 12 FPS. Można również wymusić `--cpu` lub `--mode night`.

```bash
.venv-build/Scripts/python.exe scripts/benchmark_monitor.py --sources 8 --seconds 20
.venv-build/Scripts/python.exe scripts/benchmark_monitor.py --sources 16 --seconds 20 --record
```

Wynik `cpu_logical_cores` to suma czasu CPU procesu okna i procesu kamer podzielona przez czas pomiaru. Wartość 2 oznacza obciążenie odpowiadające dwóm procesorom logicznym. `ai_fps_total` sumuje wyniki AI wszystkich źródeł. Sprawdź również `ai_fps_per_source` i 95. percentyl opóźnienia. Parametr `--input` pozwala zastąpić MJPG własnym nagraniem. Wynik `distinct_view_fps_min_mean` liczy różne klatki przekazane do wyświetlenia. `qt_heartbeat_gap` mierzy odstępy między wywołaniami timera Qt o okresie 16 ms. Test nie mierzy odświeżania fizycznego monitora ani wpływu sieci RTSP.

### Pomiary archiwalne przed automatycznym podziałem dekodowania

Ryzen 5 7500F, RTX 5060 Ti, niezależne dekodery tej samej lokalnej próbki H.264 720p25, tryb dzienny z analizą stroju, Qt poza ekranem. Każdy pomiar nastąpił po 4 sekundach rozgrzewki. Podgląd uwzględnia wyłącznie różne klatki. CPU obejmuje proces okna i proces kamer. Obciążenie GPU przez inne programy zmieniało się między próbami.

| Tryb | Źródła | Czas | AI na kamerę [kl./s] | Średni podgląd [kl./s] | CPU [rdzenie logiczne] |
|---|---:|---:|---:|---:|---:|
| TensorRT, dekoder GPU, Auto, próba 1 | 32 | 25 s | 7,52–7,72 | 8,00 | 0,99 |
| TensorRT, dekoder GPU, Auto, próba 2 | 32 | 25 s | 15,36–16,44 | 23,32 | 2,14 |
| TensorRT, dekoder GPU, model N ustawiony ręcznie | 32 | 20 s | 14,75–15,20 | 17,89 | 2,03 |
| TensorRT, dekoder GPU, Auto, zapis 32 klipów | 32 | 30 s | 11,43–11,57 | 18,94 | 3,86 |
| TensorRT, dekoder CPU, Auto | 32 | 20 s | 15,90–16,00 | 25,00 | 4,58 |
| DirectML, dekoder CPU, model N | 8 | 12 s | 16,00–17,00 | 24,28 | 1,87 |
| CPU, ograniczenie do dwóch procesorów logicznych, Auto | 2 | 25 s | 6,24–6,52 | 20,92 | 1,37 |

W obu próbach Auto z dekoderem GPU model zachował 640 × 640. W pierwszej dekoder dostarczał około 8 kl./s. Późniejszy test na zajętym komputerze z samą analizą CPU pokazał obciążenie GPU sięgające 94%. Wynik 10 analiz/s dla każdej kamery zależy od dostępnych zasobów. Test z limitem dwóch procesorów logicznych zakończył się na modelu 512 × 512. Test nagrywania potwierdził odczyt pierwszej klatki każdego klipu.

### Archiwalne pomiary sprzed połączenia wersji

Poniższe wyniki dotyczą jednego komputera z Ryzen 5 7500F i RTX 5060 Ti. Każde źródło niezależnie czytało tę samą lokalną próbkę H.264 720p25. Pomiar obejmował tryb dzienny i okno Qt poza ekranem. Kolumna AI podaje średnią dla najwolniejszej kamery. Podgląd uwzględnia wyłącznie różne klatki i jest średnią dla wszystkich kamer. W przypadku dwóch prób podano oba wyniki w kolejności wykonania.

| EXE i tryb | Źródła | Czas po rozgrzewce | AI min. [kl./s] | Podgląd [kl./s] | CPU [rdzenie logiczne] |
|---|---:|---:|---:|---:|---:|
| Standard, CPU, limit dwóch procesorów logicznych | 2 | 12 s | 4,42 | 24,83 | 1,30 |
| Standard, CPU bez limitu | 4 | 12 s | 4,58 | 25,00 | 3,06 |
| Standard, DirectML ×4, dekoder CPU | 8 | 12 s | 19,92 | 25,01 | 1,80 |
| TensorRT ×8, dekoder GPU | 32 | 30 s / 30 s | 10,47 / 10,07 | 19,40 / 10,79 | 2,59 / 2,28 |
| TensorRT ×8, dekoder GPU, zapis | 32 | 20 s / 30 s | 8,30 / 9,53 | 12,15 / 14,32 | 4,65 / 4,61 |
| TensorRT ×8, dekoder CPU | 32 | 20 s | 15,50 | 24,74 | 4,95 |
| TensorRT ×8, dekoder CPU, zapis | 32 | 20 s | 6,94 | 12,52 | 6,86 |

Przy nagrywaniu 32 klipów z opisami próg 10 analiz/s na każdej kamerze nie został utrzymany. Przy doborze sprzętu powtórz pomiar z właściwymi strumieniami i ustawieniami zapisu. Wersja okienkowa EXE po zapisaniu raportu zwraca kod 1, jeśli próg `--min-ai-fps` nie został osiągnięty.

### Wcześniejszy pomiar 32 źródeł H.264 z TensorRT FP32

Pomiary z gotowego EXE na RTX 5060 Ti po 5 s rozgrzewki. Tryb dzienny z segmentacją ubrań, model YOLO26n-seg FP32 640 × 640, batch 8, CUDA Graphs, sprzętowe dekodowanie 32 niezależnych odczytów tej samej lokalnej próbki 720p25. Próg 10 analiz/s dotyczy średniej osobno dla każdego źródła w całym okresie pomiaru. Próbka przedstawia ruch kadru na obrazie z dokumentacji. Test nie jest oceną skuteczności alarmów na oznakowanym zbiorze.

| Wariant | Analizy/s min. – maks. na kamerę | Analizy/s łącznie | Różne klatki podglądu/s min. / średnia | CPU w rdzeniach | Od odbioru do wyniku p95 |
|---|---:|---:|---:|---:|---:|
| Podgląd, 60 s | 13,43–13,73 | 435,27 | 24,08 / 24,40 | 2,98 | 137,59 ms |
| Zapis 32 klipów z opisami, 30 s | 13,27–13,50 | 428,70 | 23,97 / 24,27 | 5,33 | 146,90 ms |

Wszystkie 32 klipy zwróciły pierwszą klatkę. Pomiar podglądu dotyczy różnych klatek przekazywanych do wyświetlenia przez Qt poza ekranem. Rzeczywista przepustowość zależy też od kodeków, sceny, parametrów kamer, obciążenia GPU i zapisu na dysk. W obu próbach uruchomiono gotowy plik z katalogu projektu. Raport musi mieć nową nazwę.

```bash
args=(--benchmark --sources 32 --warmup 5 --mode day --input build/camera-h264.mp4 --min-ai-fps 10)
./dist/IntrusionMonitor.exe "${args[@]}" --seconds 60 --report build/run-preview.json
./dist/IntrusionMonitor.exe "${args[@]}" --seconds 30 --record --report build/run-record.json
```

W JSON sprawdź `batch.backend`, `batch.graph` i `ai_fps_per_source`. Pole `backend` opisuje podstawowe sesje pojedynczych klatek. Opcja `--directml-only` wyłącza TensorRT w teście, a `--batch 1` wymusza pojedyncze wywołania. Przy innym materiale podaj własny plik przez `--input`. Zachowaj porównywalną liczbę osób w kadrze.

### 32 źródła H.264 przed grupowaniem inferencji

Przykład dla lokalnej próbki 1280 × 720, 25 kl./s, z ruchem kadru. Wszystkie źródła czytają ten sam plik niezależnie. Wstaw ścieżkę do własnego pliku w miejsce `build/camera-h264.mp4`.

```bash
bench=(.venv-build/Scripts/python.exe scripts/benchmark_monitor.py --sources 32 --seconds 30 --warmup 3 --mode day --input build/camera-h264.mp4)
"${bench[@]}" --in-process --decoder cpu
"${bench[@]}" --decoder auto
"${bench[@]}" --decoder auto --record --seconds 15
```

Pojedyncze pomiary na RTX 5060 Ti, model N w trybie dziennym z DirectML.

| Wariant | CPU łącznie w rdzeniach | Różne klatki podglądu/s min. / średnia | Analizy AI/s łącznie | Przerwa Qt p95 / maks. w ms |
|---|---:|---:|---:|---:|
| Dekoder CPU w procesie okna | 3,52 | 17,87 / 24,22 | 77,97 | 28,47 / 34,99 |
| Osobny proces i D3D11VA | 2,83 | 23,87 / 24,67 | 84,57 | 20,43 / 25,00 |
| Osobny proces i D3D11VA, 32 klipy z opisami | 5,17 | 21,20 / 23,11 | 57,60 | 28,99 / 33,17 |

Powtórka z zapisem i kontrolą odczytu dała 5,03 rdzenia, średnio 21,34 kl./s podglądu i 51,87 analiz/s łącznie. Wszystkie 39 klipów zwróciło pierwszą klatkę. Jedna kamera może utworzyć kilka klipów w trakcie próby.

Przy dodatkowym dużym obciążeniu GPU w dwóch osobnych próbach bez zapisu średnia spadła do 10,91 i 20,46 kl./s. Wysoki priorytet okna nie gwarantuje przepustowości GPU. Przed wdrożeniem sprawdź docelowe kamery, ich kodeki, oświetlenie i równoczesny zapis na docelowym dysku.

### Pomiary po zmianach w podglądzie i analizie obrazu

Lokalny pomiar z DirectML i modelem N wykonano przez 12 sekund po 2 sekundach rozgrzewki, w trybie dziennym bez nagrywania. Dla 8 źródeł tabela podaje mediany trzech prób dla każdej wersji. Dla 16 źródeł wykonano jedną próbę. Polecenie do powtórzenia to `.venv-build/Scripts/python.exe scripts/benchmark_monitor.py --sources 8 --seconds 12 --mode day`.

| Etap | Źródła | CPU w rdzeniach logicznych | Podgląd na źródło (kl./s) | Analizy AI łącznie/s | Opóźnienie P95 (ms) |
|---|---:|---:|---:|---:|---:|
| Przed zmianami | 8 | 1,95 | 25,08 | 70,25 | 71,37 |
| Po zmianach renderowania i przygotowania wejścia ONNX | 8 | 1,94 | 25,08 | 62,33 | 75,71 |
| Po optymalizacji masek i analizy kolorów | 8 | 1,91 | 25,08 | 78,83 | 70,14 |
| Po zmianach | 16 | 2,63 | 25,06 | 79,75 | 65,47 |

W ostatniej serii dla 8 źródeł liczba analiz wahała się od 73,17 do 88,33 na sekundę. Dla 16 źródeł każda kamera dostała od 4,75 do 5,25 analizy na sekundę. Wyniki opisują lokalny test na powtarzanym obrazie. Różnica CPU dla 8 źródeł jest mała i wymaga dłuższego pomiaru na sprzęcie docelowym.
