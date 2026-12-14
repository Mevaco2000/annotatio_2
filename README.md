# annotat.io

Desktopowa aplikacja (Tkinter + SQLite) do annotacji i weryfikacji zbiorów danych wizji komputerowej:
bounding boxy, polygony, maski, skeletony/keypointy, punkty, polilinie i klasyfikacja.

## Uruchomienie

```powershell
conda activate torch_env          # środowisko z torch, ultralytics, open_clip, faiss, scikit-learn
pip install -r requirements.txt   # przy nowym środowisku
python app.py
```

Dane aplikacji:

| Ścieżka | Zawartość |
|---|---|
| `database/annotatio.sqlite` | baza projektów, tasków, obrazów i annotacji (zmienna `ANNOTATIO_DB_PATH` pozwala wskazać inną, np. kopię do testów) |
| `projects/` | foldery projektów: podglądy etykiet, klatki wycięte z wideo (`task_imports/`) |
| `verification_runs/` | wyniki Model in the loop i walidacji keypointów |
| `model_trainings/` | treningi YOLO |

Długie operacje (import, scalanie i podział tasków/projektów, eksport, usuwanie, analizy weryfikacji,
autoadnotacja wielu zdjęć) działają w wątku w tle; okno pokazuje wtedy ekran ładowania z postępem
(`gui/loading.py`) i nie zawiesza się.

## Ekran annotacji

Obraz jest skalowany tak, żeby dłuższy wymiar wypełnił cały dostępny obszar (zoom 100% = dopasowanie do okna),
a pole poza obrazem ma kolor tła aplikacji. Narzędzia są w pasku ikon po lewej (`gui/tool_rail.py`): rozwinięty
pasek pokazuje opisy i leży nad obrazem, więc go nie pomniejsza; kliknięcie w obraz zwija go z powrotem.
Na czas annotacji menu nawigacji zwija się do ikon (na innych stronach wraca do poprzedniego stanu).

W prawym panelu, pod listą etykiet, jest karta **Model autoadnotacji**: lista ostatnio używanych modeli
(do 8, zapamiętywana w bazie; pliki o tej samej nazwie, np. `best.pt`, są rozróżniane nazwą folderu treningu)
pokazuje tylko modele zgodne z typem etykiet projektu. Wybrany model jest używany przez „Uruchom (S)”, skrót S
i jako domyślny w oknach autoadnotacji; „Wybierz…” wskazuje nowy plik i ustawienia (tryb, implementacja, progi)
bez uruchamiania, a ikona kosza usuwa model z listy (plik zostaje na dysku).

## Etykiety w zbiorze (zmiana nazwy, usuwanie)

Przycisk **Etykiety w zbiorze** na stronie projektu (oraz w pasku narzędzi ekranu annotacji) otwiera listę etykiet
projektu z liczbą adnotacji i obrazów. Zakres wybiera się na górze okna: cały projekt albo jeden task
(z ekranu annotacji okno otwiera się od razu na bieżącym tasku). Zmiany są zapisywane od razu, każda po potwierdzeniu.

| Akcja | Cały projekt | Jeden task |
|---|---|---|
| **Zmień nazwę** (F2, dwuklik) | zmienia nazwę etykiety i wszystkich jej adnotacji | przepina adnotacje taska na etykietę o podanej nazwie; nowa nazwa dodaje do projektu etykietę tego samego typu (ze szkicem), stara etykieta zostaje |
| Nazwa innej etykiety | łączy etykiety: adnotacje przechodzą na istniejącą etykietę, a zmieniana znika z projektu | przepina adnotacje taska na istniejącą etykietę |
| **Usuń** (Delete) | usuwa etykietę z projektu razem ze wszystkimi adnotacjami (projekt musi mieć co najmniej jedną etykietę) | usuwa tylko adnotacje tej etykiety w tasku |

Łączyć można tylko etykiety tego samego typu (dla Skeleton także o tej samej liczbie keypointów). Nazwy są porównywane
bez rozróżniania wielkości liter; przy klasyfikacji obraz po połączeniu klas zachowuje jedną adnotację klasy.
Po zmianie zapisywany jest też `project.json` w folderze projektu.

## Trening YOLO etapami

W oknach **Trenuj YOLO** i **Dotrenuj YOLO** opcja „Trenuj etapami” dzieli trening na etapy po N epok (np. 50 epok
po 10). Po każdym etapie trening się zatrzymuje, a aplikacja pyta, czy od razu uruchomić następny. Wstrzymany trening
nie zajmuje RAM ani VRAM: pełny stan (wagi, EMA, optymalizator, numer epoki, najlepszy wynik) leży w checkpoincie
`training/weights/resume.pt` w folderze treningu (`model_trainings/yolo_<projekt>_<czas>/`), a postęp
w `training_session.json`. Dzięki temu można też wrócić do treningu po ponownym uruchomieniu aplikacji.

- **Wznów trening** (nagłówek strony Projekty i strony projektu) pokazuje wstrzymane treningi wszystkich projektów.
  Przy wznowieniu można zmienić liczbę epok w etapie, batch size i urządzenie.
- Harmonogram learning rate od początku obejmuje wszystkie epoki, a etap kontynuuje dokładnie od zapisanej epoki
  (ten sam zbiór, podział i optymalizator), więc przebieg odpowiada treningowi bez przerw (inna jest tylko losowa
  kolejność próbek w epokach).
- Po każdym etapie `training/weights/last.pt` i `best.pt` to gotowe modele pośrednie (np. do autoadnotacji).
  Model z pola „Zapisz wytrenowany model” jest kopiowany dopiero po ostatnim etapie.
- Trening przerwany błędem (np. brakiem pamięci) albo zamknięciem aplikacji też jest na liście („przerwany”)
  i wznawia się od ostatniej ukończonej epoki.
- „Porzuć trening” usuwa tylko checkpoint do wznowienia; modele, dataset i wyniki zostają.

## Grupy podobieństwa (CLIP)

Widok **Weryfikacja annotacji → projekt → task → Podziel na grupy podobieństwa**: grupy można filtrować po liczbie
zdjęć (od/do) i sortować, zdjęcia zaznaczać kliknięciem miniatury (lub „Zaznacz duplikaty” – wszystkie poza pierwszym
w grupie) i usuwać razem. Wyniki są zapamiętywane: po otwarciu zdjęcia „Powrót do wyników” wraca do tych samych grup,
filtrów, zaznaczenia i strony bez ponownego liczenia CLIP.

## Analiza położenia etykiet

Widok **Weryfikacja annotacji → projekt → task → Analiza położenia etykiet** (`model/label_position_service.py`),
dla etykiet z geometrią (bbox, polygon, maska, skeleton, punkt, polilinia):

- błędy: etykieta wychodzi poza obraz, nie ma poprawnych punktów, jest zdegenerowana (szerokość lub wysokość < 2 px);
- ostrzeżenia: prawdopodobny duplikat tej samej klasy na obrazie (IoU ≥ 0,9) oraz nietypowe położenie środka,
  pole lub proporcje w obrębie klasy – odporny z-score (mediana i MAD), liczony od 8 etykiet w klasie;
- dla każdej klasy i dla wszystkich razem: mapa gęstości środków etykiet (jądrowy estymator gęstości, szerokość
  pasma wg reguły Scotta) albo mapa pokrycia obrazu, typowy obszar środków (25–75%) i mediana rozmiaru.

Wyniki to dwa panele: po lewej interaktywna mapa w proporcjach obrazów taska z oznaczonymi etykietami (błąd –
czerwone kółko, ostrzeżenie – żółty trójkąt) i opcjonalnie wszystkimi etykietami klasy; najechanie pokazuje obrys
etykiety i opis problemu, a kliknięcie otwiera obraz w edytorze z zaznaczoną tą etykietą. Pod mapą tabela klas
(wybór klasy filtruje mapę i listę). Po prawej lista oznaczonych etykiet – najechanie na pozycję wskazuje ją na mapie.

Rozmiary obrazów są czytane z nagłówków plików (równolegle, z pamięcią podręczną), więc proporcje i minimalne
rozmiary są liczone w pikselach. Z listy wyników można otworzyć zdjęcie i wrócić do wyników.

## Walidacja keypointów

Widok **Weryfikacja annotacji → projekt → task → Walidacja keypointów** (etykiety typu Skeleton):

1. **Reguły strukturalne** (zawsze, bez dodatkowych pakietów): zła liczba keypointów, współrzędne poza
   obrazem lub NaN, wszystkie punkty ukryte, nakładające się keypointy, zapadnięty szkielet, zdublowana
   adnotacja, nietypowo długi/krótki odcinek (odporny z-score względem całego taska).
2. **Ranking anomalii** z pakietu `pose_data_validation`
   ([SKELETON-DATA-VALIDATION-TOOL](https://github.com/Mevaco2000/SKELETON-DATA-VALIDATION-TOOL)),
   `MergedRankingEvaluator`: regresja odległości między keypointami, tekstura LBP wokół keypointów
   w grupach podobnych obrazów (CLIP) i opcjonalnie zgodność z maską segmentacji (YOLO-seg / torchvision).

Task jest eksportowany do tymczasowego zbioru YOLO Pose (twarde linki do oryginalnych obrazów), a wyniki
trafiają do `verification_runs/keypoints_<task>_<data>/`: `keypoint_validation_report.csv`, `summary.json`,
`merged_ranking.txt`, `validation_log.txt`. Lista wyników pokazuje podgląd przycięty do szkieletu
z zaznaczonymi podejrzanymi keypointami; „Edytuj etykiety” otwiera obraz, a „Powrót do wyników” wraca do listy.

### Instalacja `pose_data_validation`

Aplikacja najpierw próbuje `import pose_data_validation`. Jeśli pakiet nie jest zainstalowany, szuka go w:

- folderze ze zmiennej środowiskowej `POSE_DATA_VALIDATION_PATH`,
- `../Validation_skeleton_klaudiusz/Skrypty/github`,
- `../SKELETON-DATA-VALIDATION-TOOL`.

Instalacja w środowisku aplikacji (bez podmiany wersji torch z `requirements.txt`):

```powershell
pip install -e D:\Politechnika\Validation_skeleton_klaudiusz\Skrypty\github --no-deps
```

Zależności pakietu (`scikit-learn`, `faiss-cpu`, `open-clip-torch`, `PyYAML`) są w `requirements.txt`.
Pierwsze użycie pobiera wagi CLIP, a przy włączonej segmentacji także wagi wybranego modelu YOLO-seg.
