"""English texts for gui.i18n, keyed by the Polish text used in the code.

- Keys must match the source text exactly (also where the source has no Polish diacritics).
- ``{0}``, ``{1}``... stand for the values of an f-string, numbered in order of appearance.
- Multi-line entries are also used line by line, and "- item" lines also match "item".
- Texts that read the same in English (e.g. "Batch size", "Model in the loop") need no entry.
"""

EN: dict[str, str] = {
    # ------------------------------------------------------------------ window shell, start page
    "Annotacja i weryfikacja zbiorów danych wizji komputerowej": "Annotation and verification of computer vision datasets",
    "NAWIGACJA": "NAVIGATION",
    "Rozwiń menu": "Expand menu",
    "Zwiń menu": "Collapse menu",
    "Projekty": "Projects",
    "Ustawienia": "Settings",
    "Weryfikacja annotacji": "Annotation checks",
    "Dokumentacja": "Documentation",
    "Lokalna baza SQLite": "Local SQLite database",
    "Powrót": "Back",
    "Powrot": "Back",
    "Witaj w annotat.io": "Welcome to annotat.io",
    "Annotacja, weryfikacja i trenowanie modeli na zbiorach danych wizji komputerowej": (
        "Annotation, verification and model training on computer vision datasets"
    ),
    "Twórz projekty, dodawaj taski i annotuj zdjęcia.": "Create projects, add tasks and annotate images.",
    "Duplikaty, konflikty etykiet, model in the loop.": "Duplicates, label conflicts, model in the loop.",
    "Funkcje aplikacji i obsługiwane formaty.": "Application features and supported formats.",
    "Skróty i dane": "Shortcuts and data",
    "Skróty klawiszowe i lokalizacje plików.": "Keyboard shortcuts and file locations.",
    "O APLIKACJI": "ABOUT",
    "Opis funkcji aplikacji": "Description of the application features",
    "Skróty klawiszowe i lokalizacje danych": "Keyboard shortcuts and data locations",
    # ------------------------------------------------------------------ settings
    "Konfiguracja aplikacji i lokalizacje danych": "Application configuration and data locations",
    "Język interfejsu": "Interface language",
    "Zmiana obowiązuje od razu i jest zapamiętywana.": "The change applies immediately and is remembered.",
    "Autoadnotacja": "Auto-labeling",
    "Pokazuj okno z podsumowaniem po uruchomieniu modelu na jednym zdjęciu": "Show a summary window after running a model on one image",
    "Po wyłączeniu wynik (np. po skrócie S) pojawia się jako krótkie powiadomienie, które samo znika. "
    "Błędy modelu są pokazywane zawsze.": (
        "When off, the result (e.g. after the S shortcut) appears as a short notification that disappears by itself. "
        "Model errors are always shown."
    ),
    "Aktualne ustawienia aplikacji:\n\n- Domyslny folder projektow: {0}\n- Zapamietywanie ostatniej strony: {1}\n"
    "- Zapamietywanie rozmiaru okna: {2}\n- Zapamietywanie ostatniej konfiguracji modelu: {3}\n"
    "- Wlasny pasek tytulu: {4}\n- Zwijany pasek boczny: {5}": (
        "Current application settings:\n\n- Default projects folder: {0}\n- Remember the last page: {1}\n"
        "- Remember the window size: {2}\n- Remember the last model configuration: {3}\n"
        "- Custom title bar: {4}\n- Collapsible sidebar: {5}"
    ),
    "tak": "yes",
    "nie": "no",
    # ------------------------------------------------------------------ projects page
    "Projekty: {0}  ·  obrazy: {1}  ·  adnotacje: {2}": "Projects: {0}  ·  images: {1}  ·  annotations: {2}",
    "Importuj dataset": "Import dataset",
    "Nowy projekt": "New project",
    "Eksportuj dataset": "Export dataset",
    "Scal projekty": "Merge projects",
    "Trenuj YOLO": "Train YOLO",
    "Usun projekt": "Delete project",
    "Usuń zaznaczony projekt": "Delete the selected project",
    "Kliknij kartę, aby ją zaznaczyć; dwuklik otwiera projekt.": "Click a card to select it; double-click opens the project.",
    "Brak projektów": "No projects",
    "Użyj przycisku 'Nowy projekt' albo 'Importuj dataset', aby zacząć.": "Use 'New project' or 'Import dataset' to get started.",
    "Brak podglądu": "No preview",
    "Taski: {0}": "Tasks: {0}",
    "Obrazy: {0}": "Images: {0}",
    "Adnotacje: {0}": "Annotations: {0}",
    "Ostatnia zmiana: {0}": "Last change: {0}",
    "Otworz projekt": "Open project",
    "Edytuj": "Edit",
    # ------------------------------------------------------------------ project page
    "Typ projektu: {0}  ·  taski: {1}": "Project type: {0}  ·  tasks: {1}",
    "Edytuj projekt": "Edit project",
    "Nowy task": "New task",
    "Scal taski": "Merge tasks",
    "Przenieś task": "Move task",
    "Podziel task": "Split task",
    "Usun task": "Delete task",
    "Usuń zaznaczony task": "Delete the selected task",
    "Brak folderu datasetu": "No dataset folder",
    "Otworz task": "Open task",
    "Brak tasków": "No tasks",
    "Użyj przycisku 'Nowy task', aby dodać pierwszy task.": "Use 'New task' to add the first task.",
    # ------------------------------------------------------------------ task page: toolbar and panels
    "Powrót do wyników": "Back to results",
    "Powrot do rankingu": "Back to ranking",
    "Usun zdjecie": "Delete image",
    "Przenieś do projektu... (W)": "Move to project... (W)",
    "Przenieś do: {0} (W)": "Move to: {0} (W)",
    "Przenieś bieżące zdjęcie (z etykietami) do: {0} (W)": "Move the current image (with its labels) to: {0} (W)",
    "Przenieś bieżące zdjęcie (z etykietami) do innego projektu (W).\n"
    "Przy pierwszym użyciu wybierzesz projekt i task docelowy.": (
        "Move the current image (with its labels) to another project (W).\n"
        "On first use you choose the target project and task."
    ),
    "Zmień cel": "Change target",
    "Zmień projekt/task, do którego przenoszone są zdjęcia": "Change the project/task images are moved to",
    "\nAktualnie: {0}": "\nCurrently: {0}",
    "Autoadnotacja obrazu": "Auto-label image",
    "Autoadnotacja taska": "Auto-label task",
    "Ostatni model (S)": "Last model (S)",
    "Dotrenuj YOLO": "Fine-tune YOLO",
    "NARZĘDZIA ANNOTACJI": "ANNOTATION TOOLS",
    "Dodaj etykietę (Enter/N)": "Add label (Enter/N)",
    "Zapisz etykietę (Enter/N)": "Save label (Enter/N)",
    "Dodaj/zapisz etykietę (Enter/N)": "Add/save label (Enter/N)",
    "Wyczyść etykiety (C)": "Clear labels (C)",
    "Kopiuj z poprzedniego (V)": "Copy from previous (V)",
    "Przesuń wszystkie etykiety": "Move all labels",
    "Zakończ przesuwanie (Enter)": "Finish moving (Enter)",
    "Cofnij": "Undo",
    "Ukryj/Odkryj keypoint (H)": "Hide/show keypoint (H)",
    "Ukryj/Odkryj keypoint": "Hide/show keypoint",
    "Kółko: zoom\nŚrodkowy / prawy przycisk: przesuwanie\nA / D: poprzednie / następne\nW: przenieś zdjęcie, S: ostatni model": (
        "Wheel: zoom\nMiddle / right button: pan\nA / D: previous / next\nW: move image, S: last model"
    ),
    "Aktywna etykieta": "Active label",
    "Brak obrazu": "No image",
    "Poprzednie (A)": "Previous (A)",
    "Poprzednie bez etykiety (Y)": "Previous unlabeled (Y)",
    "Następne bez etykiety (U)": "Next unlabeled (U)",
    "Nastepne (D)": "Next (D)",
    "ETYKIETY NA OBRAZIE": "LABELS ON IMAGE",
    "Etykieta": "Label",
    "Zrodlo": "Source",
    "Widoczny": "Visible",
    "Ukryj/Pokaz": "Hide/Show",
    "Usun label": "Delete label",
    "Powrot do strony projektu": "Back to the project page",
    "Powrot do wynikow weryfikacji": "Back to the check results",
    "Usun aktualnie wyswietlane zdjecie z taska": "Remove the displayed image from the task",
    "Uruchom model dla biezacego zdjecia": "Run a model on the current image",
    "Uruchom model dla zdjęć taska: od bieżącego do końca albo dla całego taska": (
        "Run a model on the task images: from the current one to the end or on the whole task"
    ),
    # auto-labeling model box of the task page
    "MODEL AUTOADNOTACJI": "AUTO-LABELING MODEL",
    "Uruchom (S)": "Run (S)",
    "Wybierz…": "Choose…",
    "Uruchom wybrany model dla bieżącego zdjęcia (S)": "Run the selected model on the current image (S)",
    "Wskaż plik modelu i ustaw tryb, implementację oraz progi": (
        "Choose the model file and set the mode, implementation and thresholds"
    ),
    "Usuń wybrany model z listy (plik zostaje na dysku)": "Remove the selected model from the list (the file stays on disk)",
    "Wybierz model z listy albo wskaż nowy plik przyciskiem „Wybierz…”.": (
        "Pick a model from the list or choose a new file with “Choose…”."
    ),
    "Nie wybrano modelu. Wskaż plik modelu przyciskiem „Wybierz…”.": "No model selected. Choose a model file with “Choose…”.",
    "Plik modelu nie istnieje.": "The model file does not exist.",
    "Model używany przez autoadnotację i skrót S": "Model used by auto-labeling and the S shortcut",
    "Etykiety tego projektu nie mają zgodnego trybu modelu "
    "(klasyfikacja, detekcja obiektów, pose albo segmentacja).": (
        "The labels of this project have no matching model mode (classification, object detection, pose or segmentation)."
    ),
    "Model autoadnotacji": "Auto-labeling model",
    "Zapisz model": "Save model",
    # auto-labeling scope dialog (its title "Autoadnotacja taska" is the toolbar button above)
    "Zakres zdjęć": "Image range",
    "Od bieżącego zdjęcia ({0}/{1}) do końca taska": "From the current image ({0}/{1}) to the end of the task",
    "Cały task ({0} zdjęć)": "Whole task ({0} images)",
    "Pomiń zdjęcia, które mają już adnotacje": "Skip images that already have annotations",
    "Na przetwarzanych zdjęciach poprzednie predykcje modelu są zastępowane nowymi, ręczne adnotacje zostają.": (
        "On processed images previous model predictions are replaced by new ones; manual annotations are kept."
    ),
    "Zdjęcia do przetworzenia: {0}": "Images to process: {0}",
    "Brak zdjęć do przetworzenia w wybranym zakresie.": "There are no images to process in the selected range.",
    "Powtorz ostatnia konfiguracje modelu dla biezacego zdjecia (S)": "Repeat the last model configuration on the current image (S)",
    "Dotrenuj model YOLO na danych tego taska": "Fine-tune a YOLO model on this task's data",
    "Usun wszystkie etykiety z aktualnego zdjecia (C)": "Remove all labels from the current image (C)",
    "Pomniejsz widok": "Zoom out",
    "Powieksz widok": "Zoom in",
    "Resetuj zoom do 100%": "Reset zoom to 100%",
    "Przejdź do poprzedniego zdjęcia bez etykiet (Y)": "Go to the previous image without labels (Y)",
    "Przejdź do następnego zdjęcia bez etykiet (U)": "Go to the next image without labels (U)",
    "Zmien widocznosc zaznaczonego labela": "Toggle the visibility of the selected label",
    "Usun label (Delete)": "Delete label (Delete)",
    "Wybierz etykiete": "Choose a label",
    "Wybierz etykiete do dodania": "Choose the label to add",
    "Anuluj": "Cancel",
    "Wybierz": "Choose",
    # ------------------------------------------------------------------ task page: status bar
    "Wybierz etykiete, aby annotowac obraz.": "Select a label to annotate the image.",
    "Wybierz etykietę, aby annotować obraz.": "Select a label to annotate the image.",
    "Brak geometrii do zapisania. Najpierw dodaj punkty na obrazie.": "No geometry to save. Add points on the image first.",
    "Typ: {0}. Ta etykieta nie ma zapisanego szkicu wzorcowego.": "Type: {0}. This label has no saved template sketch.",
    "Typ: {0}. Zapisany wzorzec: {1} pkt. Uzyj go na aktualnym obrazie.": "Type: {0}. Saved template: {1} pts. Use it on the current image.",
    "Klasyfikacja nie wymaga szkicu na obrazie.": "Classification does not need a sketch on the image.",
    "Nacisnij i przeciagnij myszka, aby narysowac bounding box na aktualnym obrazie.": (
        "Press and drag the mouse to draw a bounding box on the current image."
    ),
    "Kliknij punkt na aktualnym obrazie. Możesz go potem przeciągnąć lub ukryć. Postep: {0}/1. Widoczne: {1}.": (
        "Click a point on the current image. You can drag or hide it afterwards. Progress: {0}/1. Visible: {1}."
    ),
    "Klikaj kolejne punkty skeletonu. Dodane punkty możesz zaznaczyć, przeciągać i ukrywać. Postep: {0}/{1} . Widoczne: {2}.": (
        "Click the next skeleton points. Added points can be selected, dragged and hidden. Progress: {0}/{1} . Visible: {2}."
    ),
    "Klikaj kolejne punkty linii. Postep: {0}/{1} .": "Click the next line points. Progress: {0}/{1} .",
    "Klikaj wierzcholki obrysu. Postep: {0}/{1} .": "Click the outline vertices. Progress: {0}/{1} .",
    "Rysuj szkic na aktualnym obrazie zgodnie z zapisanym wzorcem.": "Draw the sketch on the current image following the saved template.",
    "Przeciagaj myszka, aby okreslic przeciwlegly rog bounding boxa.": "Drag the mouse to set the opposite corner of the bounding box.",
    "W trybie zmiany polozenia przeciagaj istniejace punkty, zamiast dodawac nowe.": (
        "In edit mode drag the existing points instead of adding new ones."
    ),
    "Klasyfikacja nie wymaga klikania na obrazie.": "Classification does not need clicking on the image.",
    "Bounding box rysuje sie przez przeciaganie myszka na obrazie.": "A bounding box is drawn by dragging the mouse on the image.",
    "Skeleton ma juz komplet punktow. Uzyj cofania albo wyczysc szkic.": "The skeleton already has all its points. Use undo or clear the sketch.",
    "Przeciagnij obraz, aby przesunac wszystkie etykiety jednoczesnie.": "Drag the image to move all labels at once.",
    "Tryb przesuwania wszystkich etykiet zakonczony.": "Moving all labels finished.",
    "Nie udalo sie zaladowac obrazu do annotacji": "Could not load the image for annotation",
    "Brak obrazu do annotacji": "No image to annotate",
    "Ukrywanie pojedynczego keypointa jest dostepne tylko dla Point i Skeleton.": (
        "Hiding a single keypoint is available only for Point and Skeleton labels."
    ),
    "Najpierw zaznacz keypoint na obrazie, a dopiero potem go ukryj lub odkryj.": "Select a keypoint on the image first, then hide or show it.",
    "Wybrany keypoint został {0}.": "The selected keypoint was {0}.",
    "ukryty": "hidden",
    "odkryty": "shown",
    "Najpierw wybierz zapisany label z listy po prawej stronie.": "Select a saved label in the list on the right first.",
    "Wybrana annotacja nie ma zapisanej geometrii do edycji.": "The selected annotation has no saved geometry to edit.",
    "Nie mozna edytowac tej annotacji bez powiazanej etykiety.": "This annotation cannot be edited without its label.",
    "Nie znaleziono etykiety powiazanej z wybrana annotacja.": "The label of the selected annotation was not found.",
    "Tryb edycji aktywny. Przeciagaj rogi/punkty, aby zmienic ksztalt, albo srodek, aby przesunac etykiete. "
    "Enter lub klik poza etykieta zapisuje zmiany.": (
        "Edit mode. Drag corners/points to reshape the label, or its middle to move it. "
        "Enter or a click outside the label saves the changes."
    ),
    "Przesuwanie etykiety. Przeciagnij rog/punkt, aby zmienic ksztalt. Enter zapisuje zmiany.": (
        "Moving the label. Drag a corner/point to reshape it. Enter saves the changes."
    ),
    "Przeciagaj zaznaczony rog bounding boxa. Srodek etykiety ja przesuwa. Enter zapisuje zmiany.": (
        "Drag the selected bounding box corner. The middle of the label moves it. Enter saves the changes."
    ),
    "Przeciagaj zaznaczony punkt. Linia lub wnetrze etykiety ja przesuwa. Enter zapisuje zmiany.": (
        "Drag the selected point. A line or the inside of the label moves it. Enter saves the changes."
    ),
    "Najpierw zapisz zmienione polozenie annotacji (Enter/N) albo wyczysc szkic, a dopiero potem zmien obraz.": (
        "Save the changed annotation (Enter/N) or clear the sketch before changing the image."
    ),
    "Najpierw zapisz zmienione polozenie annotacji albo wyczysc szkic.": "Save the changed annotation or clear the sketch first.",
    "Skopiowano etykiete '{0}'.": "Copied label '{0}'.",
    "Skopiowana etykieta nie jest dostepna w tym projekcie.": "The copied label is not available in this project.",
    "Anulowano dodawanie etykiety keypoint/pose prawym przyciskiem myszy.": "Adding the keypoint/pose label was cancelled with the right mouse button.",
    # ------------------------------------------------------------------ label types, project types, model modes
    "Klasyfikacja": "Classification",
    "Wykrywanie": "Detection",
    "Segmentacja (maska)": "Segmentation (mask)",
    "Segmentacja": "Segmentation",
    "Detekcja obiektow": "Object detection",
    "Pose / Keypointy": "Pose / Keypoints",
    "Auto (wykryj implementacje)": "Auto (detect implementation)",
    "Wyłączona": "Off",
    # ------------------------------------------------------------------ annotation checks pages
    "Wybierz projekt, a następnie task do sprawdzenia.": "Choose a project, then a task to check.",
    "Taski: {0}  ·  Obrazy: {1}  ·  Adnotacje: {2}": "Tasks: {0}  ·  Images: {1}  ·  Annotations: {2}",
    "Otwórz": "Open",
    "Brak projektów do weryfikacji.": "No projects to check.",
    "Weryfikacja / {0}": "Checks / {0}",
    "Weryfikacja / {0} / {1}": "Checks / {0} / {1}",
    "Wybierz task, który chcesz sprawdzić.": "Choose the task you want to check.",
    "Sprawdź": "Check",
    "Projekt nie zawiera tasków.": "The project has no tasks.",
    "Obrazy: {0}  ·  Adnotacje: {1}": "Images: {0}  ·  Annotations: {1}",
    "Próg CLIP": "CLIP threshold",
    "Podziel na grupy podobieństwa": "Split into similarity groups",
    "Znajdź nakładające się etykiety": "Find overlapping labels",
    "Walidacja keypointów": "Keypoint validation",
    "Reguły strukturalne + ranking anomalii keypointów (pose_data_validation)": (
        "Structural rules + keypoint anomaly ranking (pose_data_validation)"
    ),
    "Projekt nie ma etykiet typu Skeleton.": "The project has no Skeleton labels.",
    "Próg CLIP musi być liczbą z zakresu 0-1.": "The CLIP threshold must be a number between 0 and 1.",
    "Obrazy z nakładającymi się etykietami: {0} | Pary konfliktów: {1}": "Images with overlapping labels: {0} | Conflicting pairs: {1}",
    "Nie znaleziono nakładających się etykiet.": "No overlapping labels found.",
    "Obraz": "Image",
    "Konflikty": "Conflicts",
    "Nakładające się etykiety": "Overlapping labels",
    "Otwórz zaznaczony obraz": "Open the selected image",
    "Usuń nakładające się z zaznaczonych (zostaw po 1)": "Remove overlaps from the selected (keep 1 each)",
    "Usuń wszystkie nakładające się (zostaw po 1)": "Remove all overlaps (keep 1 each)",
    "Z każdej grupy nakładających się etykiet zostaje jedna - dodana najwcześniej. "
    "Etykiety, które na nic nie nachodzą, nie są zmieniane.": (
        "One label of every group of overlapping labels stays - the one added first. "
        "Labels that overlap nothing are left unchanged."
    ),
    "Zaznacz obrazy na liście.": "Select images in the list.",
    "Usuwanie nakładających się etykiet": "Removing overlapping labels",
    "Usuwanie nakładających się etykiet...": "Removing overlapping labels...",
    "Nie ma nakładających się etykiet do usunięcia.": "There are no overlapping labels to remove.",
    "Usunąć nakładające się etykiety ({0}) z obrazów ({1})?\n\n"
    "Z każdej grupy nakładających się etykiet zostanie jedna - dodana najwcześniej.": (
        "Remove overlapping labels ({0}) from images ({1})?\n\n"
        "One label of every group of overlapping labels stays - the one added first."
    ),
    "Usunięto nakładające się etykiety: {0}.": "Overlapping labels removed: {0}.",
    "Grupy podobnych obrazów: {0}": "Groups of similar images: {0}",
    "Usuń duplikaty ze wszystkich grup (zostaw po 1)": "Remove duplicates from all groups (keep 1 each)",
    "Poprzednia": "Previous",
    "Nastepna": "Next",
    "Następna": "Next",
    "Grupa {0} | {1} obrazów": "Group {0} | {1} images",
    "Usuń duplikaty z grupy": "Remove duplicates from the group",
    "Usuń całą grupę": "Remove the whole group",
    "Pokaż więcej zdjęć z tej grupy ({0})": "Show more images from this group ({0})",
    "Strona {0} / {1}": "Page {0} / {1}",
    "Nie znaleziono podobnych obrazów dla wybranego progu CLIP.": "No similar images found for the selected CLIP threshold.",
    "Przygotowywanie podglądów: {0} / {1}": "Preparing previews: {0} / {1}",
    "Usuń": "Delete",
    "Ranking błędu predykcji | średni błąd: {0}": "Prediction error ranking | mean error: {0}",
    "Brak wyników rankingu do wyświetlenia.": "No ranking results to show.",
    "użyty": "used",
    "Błąd: {0} | względem średniej: {1}x": "Error: {0} | relative to the mean: {1}x",
    "Etap 2: {0} | etykiety: {1} | referencje: {2} | predykcje: {3}": "Stage 2: {0} | labels: {1} | references: {2} | predictions: {3}",
    "Edytuj etykiety": "Edit labels",
    "Walidacja keypointów: {0} | adnotacje: {1} | oznaczone: {2} (błędy: {3}, ostrzeżenia: {4})": (
        "Keypoint validation: {0} | annotations: {1} | flagged: {2} (errors: {3}, warnings: {4})"
    ),
    "Oczekiwana liczba keypointów: {0} | obrazy bez tej etykiety: {1} / {2}": (
        "Expected keypoint count: {0} | images without this label: {1} / {2}"
    ),
    "Raport CSV: {0}/{1}": "CSV report: {0}/{1}",
    "Pokaż tylko oznaczone": "Show flagged only",
    "Otwórz folder raportu": "Open report folder",
    "BŁĄD": "ERROR",
    "Brak adnotacji do wyświetlenia.": "No annotations to show.",
    "Brak oznaczonych adnotacji - nie znaleziono problemów.": "No flagged annotations - no problems found.",
    "Ranking ML: ": "ML ranking: ",
    "Ranking ML: {0}": "ML ranking: {0}",
    "Brak problemów strukturalnych.": "No structural problems.",
    "ranking #{0} | wynik {1}": "ranking #{0} | score {1}",
    ", najgorszy odcinek {0}-{1}": ", worst segment {0}-{1}",
    "odległości #{0}{1}": "distances #{0}{1}",
    "poza maską: ": "outside mask: ",
    "podejrzane keypointy: ": "suspicious keypoints: ",
    "Bez rankingu ML.": "No ML ranking.",
    "Ranking Model in the loop": "Model in the loop ranking",
    # ------------------------------------------------------------------ controller: progress and messages
    "Trwa import datasetu. To moze potrwac chwile...": "Importing the dataset. This may take a while...",
    "Zaimportowane annotacje: {0}": "Imported annotations: {0}",
    "Import obrazu {0}/{1}: {2}": "Importing image {0}/{1}: {2}",
    "Import zakonczony": "Import finished",
    "Import klatek z wideo": "Importing video frames",
    "Trwa import klatek. To moze potrwac chwile...": "Importing frames. This may take a while...",
    "Zaimportowane klatki: {0}": "Imported frames: {0}",
    "Import klatki {0}/{1}: {2}": "Importing frame {0}/{1}: {2}",
    "Import klatek zakonczony": "Frame import finished",
    "Trwa operacja...": "Operation in progress...",
    "Operacja zakonczona.": "Operation finished.",
    "Brak obrazow do oznaczenia.": "No images to label.",
    "Dla tego projektu obslugiwane sa tylko zgodne tryby modelowe zalezne od typu etykiet: "
    "klasyfikacja, detekcja obiektow, pose albo segmentacja.": (
        "This project has no compatible model mode. Supported modes depend on the label types: "
        "classification, object detection, pose or segmentation."
    ),
    "Autolabeling taska": "Auto-labeling the task",
    "Dodano {0} annotacji z modelu.": "Added {0} annotations from the model.",
    "Przetworzono {0} obrazow i dodano {1} annotacji z modelu.": "Processed {0} images and added {1} annotations from the model.",
    "\n... i jeszcze {0} bledow.": "\n... and {0} more errors.",
    "Przetworzono {0} obrazow. Dodano {1} annotacji. Bledy: {2}.\n\n{3}": "Processed {0} images. Added {1} annotations. Errors: {2}.\n\n{3}",
    "Wyszukiwanie duplikatów CLIP": "CLIP duplicate search",
    "Ładowanie modelu CLIP...": "Loading the CLIP model...",
    "Przygotowanie embeddingów obrazów.": "Preparing image embeddings.",
    "Ładowanie modelu CLIP": "Loading the CLIP model",
    "Generowanie embeddingów obrazów": "Generating image embeddings",
    "Porównywanie embeddingów": "Comparing embeddings",
    "Przygotowywanie grup duplikatów": "Preparing duplicate groups",
    "Wyszukiwanie duplikatów": "Duplicate search",
    "Usuwanie obrazu z taska": "Removing an image from the task",
    "Usunąć '{0}' z taska i jego adnotacji?\n\nPlik źródłowy pozostanie na dysku.": (
        "Remove '{0}' and its annotations from the task?\n\nThe source file stays on disk."
    ),
    "Ta grupa nie zawiera duplikatów do usunięcia.": "This group has no duplicates to remove.",
    "Usuwanie duplikatów": "Removing duplicates",
    "Usuwanie duplikatów z grupy": "Removing duplicates from the group",
    "Pozostawić '{0}' i usunąć pozostałe obrazy z taska wraz z ich adnotacjami?\n\n"
    "Do usunięcia: {1}. Pliki źródłowe pozostaną na dysku.": (
        "Keep '{0}' and remove the other images and their annotations from the task?\n\n"
        "To remove: {1}. Source files stay on disk."
    ),
    "Ta grupa nie zawiera obrazów do usunięcia.": "This group has no images to remove.",
    "Usuwanie grupy podobieństwa": "Removing a similarity group",
    "Usuwanie całej grupy podobieństwa": "Removing the whole similarity group",
    "Usunąć wszystkie obrazy z grupy ({0}) z taska wraz z ich adnotacjami?\n\nPliki źródłowe pozostaną na dysku.": (
        "Remove all images of the group ({0}) and their annotations from the task?\n\nSource files stay on disk."
    ),
    "Nie ma duplikatów do usunięcia.": "There are no duplicates to remove.",
    "Usuwanie duplikatów ze wszystkich grup": "Removing duplicates from all groups",
    "Pozostawić po jednym obrazie w każdej z {0} grup i usunąć pozostałe obrazy z taska wraz z ich adnotacjami?\n\n"
    "Do usunięcia: {1}. Pliki źródłowe pozostaną na dysku.": (
        "Keep one image in each of the {0} groups and remove the other images and their annotations from the task?\n\n"
        "To remove: {1}. Source files stay on disk."
    ),
    "Model in the loop - podgląd treningu": "Model in the loop - training preview",
    "Przygotowanie zbioru YOLO i modelu nano.": "Preparing the YOLO dataset and the nano model.",
    "Wybrane urządzenie: {0}.": "Selected device: {0}.",
    "Etap 1: trening całego zbioru": "Stage 1: training on the whole dataset",
    "Etap 1: obliczanie błędów": "Stage 1: computing errors",
    "Etap 2: dotrenowanie po odrzuceniu próbek": "Stage 2: fine-tuning after rejecting samples",
    "Etap 2: końcowa weryfikacja całego zbioru": "Stage 2: final check of the whole dataset",
    "Projekt nie ma etykiet typu Skeleton - nie ma czego walidować.": "The project has no Skeleton labels - there is nothing to validate.",
    "Sprawdzanie pakietu pose_data_validation...": "Checking the pose_data_validation package...",
    "Przygotowanie walidacji...": "Preparing validation...",
    "Reguły strukturalne i eksport zbioru.": "Structural rules and dataset export.",
    "Najpierw wybierz projekt.": "Select a project first.",
    "Wybrany projekt nie ma tasków.": "The selected project has no tasks.",
    "Trening YOLO obsługuje projekty z bboxami, segmentacją albo keypointami.": (
        "YOLO training supports projects with bounding boxes, segmentation or keypoints."
    ),
    "Projekt: {0}. Taski: {1}.": "Project: {0}. Tasks: {1}.",
    "Podział danych: trening {0}% | walidacja {1}%.": "Data split: training {0}% | validation {1}%.",
    "Przygotowanie datasetu": "Preparing the dataset",
    "Trening modelu": "Model training",
    "Trening zakończony. Zapisany model:\n{0}": "Training finished. Saved model:\n{0}",
    "Brak projektów z taskami, które obsługują trening YOLO (bbox, segmentacja lub keypointy).": (
        "No project has tasks that support YOLO training (bounding boxes, segmentation or keypoints)."
    ),
    "Wagi startowe: {0}": "Initial weights: {0}",
    "Dotrenowanie modelu": "Model fine-tuning",
    "Dotrenowanie zakończone. Zapisany model:\n{0}": "Fine-tuning finished. Saved model:\n{0}",
    "Nie znaleziono wybranego obrazu.": "The selected image was not found.",
    "Weryfikacja": "Checks",
    "Blad walidacji": "Validation error",
    "Edycja projektu": "Edit project",
    "Usuwanie powiązanych adnotacji": "Removing related annotations",
    "Usunięcie etykiet lub zmiana ich typu usunie {0} powiązanych adnotacji. Kontynuować?": (
        "Removing labels or changing their type will delete {0} related annotations. Continue?"
    ),
    "Eksportowanie datasetu...": "Exporting the dataset...",
    "Dane zostaly zapisane do:\n{0}": "Data was saved to:\n{0}",
    "\n\nPominieto {0} obrazow, ktorych plikow nie ma na dysku, np.:\n{1}": (
        "\n\nSkipped {0} images whose files are missing on disk, e.g.:\n{1}"
    ),
    "Eksport zakonczony": "Export finished",
    "Dataset zostal zaimportowany. Utworzono nowy projekt i task automatycznie.": (
        "The dataset was imported. A new project and task were created automatically."
    ),
    "\n\nPominieto {0} obrazow, bo nie znaleziono ich plikow dla annotacji.": (
        "\n\nSkipped {0} images because their files were not found for the annotations."
    ),
    "Pominieto {0} obrazow, bo nie znaleziono ich plikow dla annotacji.": (
        "Skipped {0} images because their files were not found for the annotations."
    ),
    "Potrzebujesz co najmniej dwoch projektow.": "You need at least two projects.",
    "\n... i jeszcze {0}": "\n... and {0} more",
    "Sposob scalania etykiet": "How to merge labels",
    "Wybrane projekty zawieraja etykiety o tej samej nazwie i typie:\n\n{0}\n\n"
    "Tak - polacz je w jedna wspolna etykiete.\n"
    "Nie - zachowaj osobne etykiety (nazwa etykiety z projektu zrodlowego otrzyma dopisek).\n"
    "Anuluj - przerwij scalanie.": (
        "The selected projects contain labels with the same name and type:\n\n{0}\n\n"
        "Yes - merge them into one shared label.\n"
        "No - keep separate labels (the label from the source project gets a suffix).\n"
        "Cancel - stop merging."
    ),
    "Rozpoczynanie scalania projektow...": "Starting the project merge...",
    "Scalone projekty: {0} / {1}": "Merged projects: {0} / {1}",
    "Scalanie projektu {0}/{1}: {2}": "Merging project {0}/{1}: {2}",
    "Scalanie zakonczone.": "Merge finished.",
    "Scalono {0} projektow do wybranego projektu.": "Merged {0} projects into the selected project.",
    "\nUsunieto projekty zrodlowe: {0}.": "\nRemoved source projects: {0}.",
    "Czy na pewno usunac projekt '{0}' wraz z jego taskami?": "Are you sure you want to delete project '{0}' with its tasks?",
    "Usuwanie projektu": "Deleting project",
    "Usuwanie projektu '{0}'...": "Deleting project '{0}'...",
    "Potrzebujesz co najmniej dwoch taskow w projekcie.": "You need at least two tasks in the project.",
    "Scalanie przerwane. Scalone taski: {0}/{1}.\n\n{2}": "Merge interrupted. Merged tasks: {0}/{1}.\n\n{2}",
    "Scalono {0} taskow do wybranego taska.": "Merged {0} tasks into the selected task.",
    "\nUsunieto taski zrodlowe: {0}.": "\nRemoved source tasks: {0}.",
    "Projekt nie zawiera taska z co najmniej dwoma obrazami.": "The project has no task with at least two images.",
    "Utworzono {0} nowych tasków.": "Created {0} new tasks.",
    "\nOryginalny task pozostał bez zmian.": "\nThe original task was left unchanged.",
    "\nOryginalny task został usunięty.": "\nThe original task was deleted.",
    "Brak innego projektu tego samego typu, do którego można przenieść task.": (
        "There is no other project of the same type to move the task to."
    ),
    "Przenieść task '{0}' z projektu '{1}' do '{2}'?\n\nBrakujące etykiety zostaną dodane do projektu docelowego.": (
        "Move task '{0}' from project '{1}' to '{2}'?\n\nMissing labels will be added to the target project."
    ),
    "Przenoszenie taska '{0}'...": "Moving task '{0}'...",
    "Task '{0}' został przeniesiony do projektu '{1}'.": "Task '{0}' was moved to project '{1}'.",
    "Najpierw otworz projekt.": "Open a project first.",
    "Najpierw wybierz task.": "Select a task first.",
    "Nie znaleziono wybranego taska.": "The selected task was not found.",
    "Czy na pewno usunac task '{0}'?": "Are you sure you want to delete task '{0}'?",
    "Usuwanie taska": "Deleting task",
    "Usuwanie taska '{0}'...": "Deleting task '{0}'...",
    "Brak kolejnego obrazu bez etykiety.": "There is no further image without labels.",
    "Brak poprzedniego obrazu bez etykiety.": "There is no previous image without labels.",
    "Nawigacja": "Navigation",
    "Adnotacje": "Annotations",
    "Ten task nie ma obrazow.": "This task has no images.",
    "Najpierw wybierz etykiete do skopiowania.": "Select a label to copy first.",
    "To jest pierwsze zdjecie, nie ma skad skopiowac etykiety.": "This is the first image, there is nothing to copy labels from.",
    "Na wczesniejszych zdjeciach nie ma annotacji dla wybranej etykiety.": "Earlier images have no annotations for the selected label.",
    "Usuwanie etykiet": "Removing labels",
    "Usunac wszystkie etykiety z aktualnego zdjecia ({0})?": "Remove all labels from the current image ({0})?",
    "Usuwanie zdjęcia": "Removing image",
    # Assembled from pieces in AppController.delete_current_image.
    "Usunąć '{0}' z taska razem z {1} etykietami?": "Remove '{0}' with its {1} labels from the task?",
    "Usunąć '{0}' z taska?": "Remove '{0}' from the task?",
    "Plik źródłowy pozostanie na dysku.": "The source file stays on disk.",
    "{0} / {1} (nowy task)": "{0} / {1} (new task)",
    "Brak innego projektu typu '{0}', do którego można przenieść zdjęcie.": "There is no other project of type '{0}' to move the image to.",
    "Zdjęcia będą przenoszone do: {0}": "Images will be moved to: {0}",
    "Ten task nie ma zdjęć.": "This task has no images.",
    "Przenieś zdjęcie": "Move image",
    "Przeniesiono '{0}' do: {1} / {2}": "Moved '{0}' to: {1} / {2}",
    "Uruchomic autoadnotacje dla wszystkich {0} obrazow w tym tasku?": "Run auto-labeling on all {0} images of this task?",
    "Brak zapisanej konfiguracji ostatniego modelu. Najpierw uruchom autoadnotacje i zatwierdz ustawienia modelu.": (
        "No saved configuration of the last model. Run auto-labeling first and confirm the model settings."
    ),
    "Ostatnio zapisany model nie pasuje do aktualnego projektu lub etykiet. "
    "Otworz zwykle okno autoadnotacji i wybierz konfiguracje ponownie.": (
        "The last saved model does not match the current project or labels. "
        "Open the regular auto-labeling window and choose the configuration again."
    ),
}

# ---------------------------------------------------------------------- dialogs (gui/dialogs.py)
EN.update(
    {
        # export / import dataset
        "Format eksportu": "Export format",
        "Kopiuj obrazy razem z etykietami": "Copy images together with labels",
        "Folder docelowy": "Target folder",
        "Eksportuj": "Export",
        "Eksport": "Export",
        "Kopiowanie obrazów: wlaczone.": "Copying images: on.",
        "Kopiowanie obrazów: wylaczone.": "Copying images: off.",
        "{0}\n\nStruktura po eksporcie:\n{1}\n\n{2}": "{0}\n\nStructure after export:\n{1}\n\n{2}",
        "Wybierz folder eksportu": "Choose the export folder",
        "Wybierz folder docelowy.": "Choose the target folder.",
        "Nazwa taska (opcjonalnie)": "Task name (optional)",
        "Format annotacji": "Annotation format",
        "Importuj": "Import",
        "Wybierz folder datasetu": "Choose the dataset folder",
        "Wybierz folder datasetu.": "Choose the dataset folder.",
        "Wybierz format annotacji.": "Choose the annotation format.",
        "Filtr typow etykiet": "Label type filter",
        "Wykryto wiele typow etykiet. Wybierz, co importowac:": "Several label types were detected. Choose what to import:",
        "Wybierz przynajmniej jeden typ etykiety.": "Choose at least one label type.",
        # merge projects / tasks, split, move task
        "Projekt docelowy": "Target project",
        "Projekty zrodlowe do scalenia (mozesz wybrac wiele)": "Source projects to merge (you can choose several)",
        "Wybierz wszystkie": "Select all",
        "Wyczysc wybor": "Clear selection",
        "Usun projekty zrodlowe po udanym scaleniu": "Delete the source projects after a successful merge",
        "Scal": "Merge",
        "Scalanie projektow": "Merging projects",
        "Wybierz projekt docelowy.": "Choose the target project.",
        "Wybierz przynajmniej jeden projekt zrodlowy.": "Choose at least one source project.",
        "Nie znaleziono wybranego projektu docelowego.": "The selected target project was not found.",
        "Lista projektow zrodlowych po odfiltrowaniu projektu docelowego jest pusta.": (
            "After excluding the target project, the list of source projects is empty."
        ),
        "Task docelowy": "Target task",
        "Taski zrodlowe do scalenia (mozesz wybrac wiele)": "Source tasks to merge (you can choose several)",
        "Usun taski zrodlowe po udanym scaleniu": "Delete the source tasks after a successful merge",
        "Scalanie taskow": "Merging tasks",
        "Wybierz task docelowy.": "Choose the target task.",
        "Wybierz przynajmniej jeden task zrodlowy.": "Choose at least one source task.",
        "Nie znaleziono wybranego taska docelowego.": "The selected target task was not found.",
        "Lista taskow zrodlowych po odfiltrowaniu taska docelowego jest pusta.": (
            "After excluding the target task, the list of source tasks is empty."
        ),
        "{0} | obrazy: {1}": "{0} | images: {1}",
        "Task do podziału": "Task to split",
        "Liczba nowych tasków": "Number of new tasks",
        "Usuń oryginalny task po udanym podziale": "Delete the original task after a successful split",
        "Podziel": "Split",
        "Podaj poprawną liczbę części.": "Enter a valid number of parts.",
        "Liczba części jest większa od liczby obrazów.": "The number of parts is larger than the number of images.",
        "Rozmiary nowych tasków: {0} obrazów": "Sizes of the new tasks: {0} images",
        "Podział taska": "Split task",
        "Wybierz task i liczbę części od 2 do liczby jego obrazów.": "Choose a task and a number of parts from 2 to its image count.",
        "Task do przeniesienia": "Task to move",
        "Przenieś": "Move",
        "Przenoszenie taska": "Moving a task",
        "Wybierz task i projekt docelowy.": "Choose the task and the target project.",
        # move image target
        "Zapisz cel": "Save target",
        "Cel przenoszenia zdjęć": "Image move target",
        "Dokąd przenosić zdjęcia?": "Where should images be moved?",
        "Wybrany cel zostanie zapamiętany dla projektu '{0}' - kolejne zdjęcia będą przenoszone od razu jednym kliknięciem. "
        "Cel zmienisz przyciskiem z ołówkiem obok.": (
            "The chosen target is remembered for project '{0}' - further images are moved right away with one click. "
            "Change the target with the pencil button next to it."
        ),
        "Nazwa nowego taska": "New task name",
        "Brakujące etykiety zostaną dodane do projektu docelowego.": "Missing labels will be added to the target project.",
        "{0}  ({1} obr.)": "{0}  ({1} img.)",
        "Przenoszenie zdjęć": "Moving images",
        "Podaj nazwę nowego taska.": "Enter the new task name.",
        # create / edit project and labels
        "Wybierz zdjęcie przykładowe, aby przygotować szkic etykiety.": "Choose a sample image to prepare the label sketch.",
        "Nazwa projektu": "Project name",
        "Typ projektu": "Project type",
        "Folder zapisu projektu": "Project storage folder",
        "Wybierz folder": "Choose folder",
        "Dodaj etykietę startową": "Add an initial label",
        "Nazwa etykiety": "Label name",
        "Typ etykiety": "Label type",
        "Zdjęcie przykładowe dla etykiety": "Sample image for the label",
        "Wybierz zdjęcie": "Choose image",
        "Interaktywny podgląd etykiety": "Interactive label preview",
        "Punkty skeletonu": "Skeleton points",
        "Wyczyść szkic": "Clear sketch",
        "Dodaj etykietę": "Add label",
        "Zapisz zmiany etykiety": "Save label changes",
        "Wyczyść pola": "Clear fields",
        "Usuń zaznaczoną": "Delete selected",
        "Typ": "Type",
        "Zdjęcie przykładowe": "Sample image",
        "Szkic": "Sketch",
        "Utwórz projekt": "Create project",
        "Zapisz zmiany": "Save changes",
        "Wybierz folder dla projektów": "Choose the folder for projects",
        "Wybierz zdjęcie przykładowe": "Choose a sample image",
        "Obrazy": "Images",
        "Wybierz zdjęcie przykładowe, aby zobaczyć podgląd.": "Choose a sample image to see the preview.",
        "Brak Pillow. Nie mogę wyrenderować podglądu obrazu.": "Pillow is missing. Cannot render the image preview.",
        "Wybrane zdjęcie nie istnieje.": "The selected image does not exist.",
        "Nie udało się odczytać wybranego obrazu.": "Could not read the selected image.",
        "Typ klasyfikacja nie wymaga klikanego szkicu. Zdjęcie działa tu jako referencja.": (
            "The classification type needs no clicked sketch. The image serves as a reference."
        ),
        "Bounding box rysuje sie przez przeciaganie myszka na podgladzie.": "A bounding box is drawn by dragging the mouse on the preview.",
        "Skeleton ma już komplet punktów. Użyj Cofnij albo Wyczyść szkic.": "The skeleton already has all its points. Use Undo or Clear sketch.",
        "Projekt klasyfikacyjny nie wymaga zdjęcia przykładowego ani szkicu etykiety.": (
            "A classification project needs no sample image or label sketch."
        ),
        "Wybierz zdjęcie przykładowe, aby zobaczyć podgląd i przygotować szkic etykiety.": (
            "Choose a sample image to see the preview and prepare the label sketch."
        ),
        "Klikaj kolejne punkty skeletonu: {0}/{1}.": "Click the next skeleton points: {0}/{1}.",
        "Nacisnij i przeciagnij myszka, aby narysowac bounding box na obrazie.": "Press and drag the mouse to draw a bounding box on the image.",
        "Klikaj wierzchołki obszaru. Aktualnie: {0} punktów.": "Click the area vertices. Currently: {0} points.",
        "Klikaj kolejne punkty linii. Aktualnie: {0} punktów.": "Click the next line points. Currently: {0} points.",
        "Kliknij pojedynczy punkt referencyjny na obrazie.": "Click a single reference point on the image.",
        "Zaznacz szkic etykiety na obrazie.": "Mark the label sketch on the image.",
        "Po wybraniu zdjęcia przykładowego zaznacz szkic etykiety na podglądzie.": (
            "After choosing a sample image, mark the label sketch on the preview."
        ),
        "Skeleton musi mieć dokładnie {0} punktów.": "The skeleton must have exactly {0} points.",
        "Bounding box wymaga przeciagniecia myszka od jednego rogu do przeciwleglego.": (
            "A bounding box needs a mouse drag from one corner to the opposite one."
        ),
        "Typ Point wymaga dokładnie jednego punktu.": "The Point type needs exactly one point.",
        "Polyline wymaga co najmniej dwóch punktów.": "A polyline needs at least two points.",
        "Polygon i maska wymagają co najmniej trzech punktów.": "A polygon and a mask need at least three points.",
        "{0} pkt": "{0} pts",
        "Brak danych": "Missing data",
        "Podaj nazwę etykiety.": "Enter the label name.",
        "Nieprawidłowa ścieżka": "Invalid path",
        "Wybrane zdjęcie przykładowe nie istnieje.": "The selected sample image does not exist.",
        "Niepełny szkic": "Incomplete sketch",
        "Edycja etykiety": "Edit label",
        "Najpierw zaznacz etykietę na liście.": "Select a label in the list first.",
        "Wybrane zdjęcie podglądowe nie istnieje.": "The selected preview image does not exist.",
        "Podaj nazwę projektu.": "Enter the project name.",
        "Dodaj przynajmniej jedną etykietę startową.": "Add at least one initial label.",
        "Nazwy etykiet muszą być unikalne.": "Label names must be unique.",
        "Nieprawidłowe etykiety": "Invalid labels",
        "Wybierz folder, w którym mają być zapisywane projekty.": "Choose the folder where projects are stored.",
        "Projekt typu Klasyfikacja może zawierać wyłącznie etykiety typu Klasyfikacja.": (
            "A Classification project can contain only Classification labels."
        ),
        # auto-labeling progress
        "Przygotowanie autolabelingu...": "Preparing auto-labeling...",
        "Autolabeling obrazu {0}/{1}: {2}": "Auto-labeling image {0}/{1}: {2}",
        "Dodane annotacje lacznie: {0}": "Annotations added in total: {0}",
        "Kończenie bieżącego kroku obliczeń.": "Finishing the current computation step.",
        # model in the loop / keypoint validation options
        "Epoki etapu 1": "Stage 1 epochs",
        "Odrzucane próbki z największym błędem (%)": "Rejected samples with the largest error (%)",
        "Epoki etapu 2": "Stage 2 epochs",
        "Urządzenie treningowe": "Training device",
        "CUDA niedostępna w bieżącym interpreterze PyTorch.": "CUDA is not available in the current PyTorch interpreter.",
        "Uruchom": "Run",
        "Wprowadź poprawne wartości liczbowe.": "Enter valid numeric values.",
        "Epoki muszą być dodatnie, a procent odrzucenia musi być w zakresie 0-99.": (
            "Epochs must be positive and the rejection percentage must be between 0 and 99."
        ),
        "Etykieta (Skeleton)": "Label (Skeleton)",
        "Reguły strukturalne są sprawdzane zawsze: liczba keypointów, współrzędne poza obrazem lub NaN, "
        "ukryte i nakładające się keypointy, zdublowane adnotacje, nietypowe długości odcinków.": (
            "Structural rules are always checked: keypoint count, coordinates outside the image or NaN, "
            "hidden and overlapping keypoints, duplicated annotations, unusual segment lengths."
        ),
        "Ranking anomalii ML (pakiet pose_data_validation)": "ML anomaly ranking (pose_data_validation package)",
        "Waga: odległości między keypointami": "Weight: distances between keypoints",
        "Waga: tekstura LBP wokół keypointów": "Weight: LBP texture around keypoints",
        "Waga: zgodność z maską segmentacji": "Weight: agreement with the segmentation mask",
        "Model regresji odległości": "Distance regression model",
        "Model segmentacji": "Segmentation model",
        "Klasa obiektu w segmentacji": "Object class in segmentation",
        "Oznacz jako podejrzane top % rankingu": "Flag the top % of the ranking as suspicious",
        "Urządzenie (CLIP / segmentacja)": "Device (CLIP / segmentation)",
        "Segmentacja jest opcjonalna: gdy jest włączona, osoby z widocznymi keypointami poza maską trafiają na początek "
        "rankingu (także przy wadze 0). Pierwsze użycie pobiera wagi CLIP/YOLO z internetu.": (
            "Segmentation is optional: when enabled, people with visible keypoints outside the mask go to the top of "
            "the ranking (even with weight 0). The first use downloads CLIP/YOLO weights from the internet."
        ),
        "Wybierz etykietę typu Skeleton.": "Choose a Skeleton label.",
        "Wagi nie mogą być ujemne.": "Weights cannot be negative.",
        "Waga segmentacji wymaga wybrania modelu segmentacji.": "The segmentation weight requires a segmentation model.",
        "Suma wag musi być dodatnia.": "The sum of the weights must be positive.",
        "Podaj klasę obiektu dla segmentacji (np. person).": "Enter the object class for segmentation (e.g. person).",
        "Procent oznaczanych próbek musi być w zakresie 0-50.": "The percentage of flagged samples must be between 0 and 50.",
        # YOLO training / fine-tuning
        "Trenowanie YOLO": "YOLO training",
        "Trening: {0}% | Walidacja: {1}%": "Training: {0}% | Validation: {1}%",
        "Projekt: {0}": "Project: {0}",
        "Taski użyte do treningu": "Tasks used for training",
        "{0}  |  obrazy: {1}  |  adnotacje: {2}": "{0}  |  images: {1}  |  annotations: {2}",
        "Wagi startowe YOLO": "Initial YOLO weights",
        "Wybierz plik": "Choose file",
        "Zapisz wytrenowany model .pt (opcjonalnie)": "Save the trained .pt model (optional)",
        "Liczba epok": "Number of epochs",
        "Rozmiar obrazu": "Image size",
        "Urządzenie": "Device",
        "Dane walidacyjne (%)": "Validation data (%)",
        "Trenuj": "Train",
        "Wagi YOLO": "YOLO weights",
        "Wszystkie": "All",
        "Wybierz wagi YOLO": "Choose YOLO weights",
        "Zapisz wytrenowany model": "Save the trained model",
        "Wybierz co najmniej jeden task i wagi startowe.": "Choose at least one task and the initial weights.",
        "Podaj dodatnią liczbę epok, batch size i rozmiar obrazu co najmniej 32.": (
            "Enter a positive number of epochs and batch size, and an image size of at least 32."
        ),
        "Dotrenowanie YOLO": "YOLO fine-tuning",
        "Brak projektów dostępnych do dotrenowania YOLO.": "No projects are available for YOLO fine-tuning.",
        "Projekt i taski do dotrenowania": "Project and tasks to fine-tune on",
        "Projekt": "Project",
        "Taski użyte do dotrenowania": "Tasks used for fine-tuning",
        "Wagi modelu do dotrenowania (.pt)": "Model weights to fine-tune (.pt)",
        "Zapisz dotrenowany model .pt (opcjonalnie)": "Save the fine-tuned .pt model (optional)",
        "Dotrenuj": "Fine-tune",
        "Dostępne taski: {0}": "Available tasks: {0}",
        "Wybierz model YOLO do dotrenowania": "Choose the YOLO model to fine-tune",
        "Zapisz dotrenowany model": "Save the fine-tuned model",
        "Wybierz co najmniej jeden task do dotrenowania.": "Choose at least one task for fine-tuning.",
        "Wskaż model .pt do dotrenowania.": "Choose the .pt model to fine-tune.",
        "Przygotowanie treningu...": "Preparing training...",
        "Epoka: -": "Epoch: -",
        "Oczekiwanie na pierwsze metryki.": "Waiting for the first metrics.",
        "Dziennik": "Log",
        "Postęp: {0} / {1}": "Progress: {0} / {1}",
        "Trening działa w tle - okno można zminimalizować i przywrócić z paska zadań.": (
            "Training runs in the background - you can minimize this window and restore it from the taskbar."
        ),
        "Minimalizuj": "Minimize",
        # model inference dialog
        "Uruchom model": "Run model",
        "Wybierz model .onnx, .pt/.pth/.ts/.jit/.ckpt albo TensorFlow (.h5/.keras/.tflite lub katalog SavedModel). "
        "Plik klas jest opcjonalny - bez niego zostanie uzyta kolejnosc etykiet projektu.": (
            "Choose a .onnx, .pt/.pth/.ts/.jit/.ckpt or TensorFlow model (.h5/.keras/.tflite or a SavedModel folder). "
            "The class file is optional - without it the order of the project labels is used."
        ),
        "Tryb inferencji": "Inference mode",
        "Plik modelu": "Model file",
        "Implementacja modelu": "Model implementation",
        "Plik klas (opcjonalny)": "Class file (optional)",
        "Wybierz klasy": "Choose classes",
        "Wybierz model": "Choose model",
        "Modele inferencyjne": "Inference models",
        "Wybierz plik klas": "Choose the class file",
        "Pliki tekstowe": "Text files",
        "Model zwroci jedna etykiete dla aktualnego obrazu. Wybrana implementacja: {0}.": (
            "The model returns one label for the current image. Selected implementation: {0}."
        ),
        "Model zwroci keypointy dla aktualnego obrazu i zapisze je jako Point albo Skeleton. Wybrana implementacja: {0}.": (
            "The model returns keypoints for the current image and saves them as Point or Skeleton. Selected implementation: {0}."
        ),
        "Model zwroci maske lub obrys dla aktualnego obrazu i zapisze go jako Polygon albo Segmentacja (maska). "
        "Wybrana implementacja: {0}.": (
            "The model returns a mask or an outline for the current image and saves it as Polygon or Segmentation (mask). "
            "Selected implementation: {0}."
        ),
        "Model zwroci bounding boxy dla aktualnego obrazu. Wybrana implementacja: {0}.": (
            "The model returns bounding boxes for the current image. Selected implementation: {0}."
        ),
        "Wybierz tryb inferencji.": "Choose the inference mode.",
        "Wybierz plik modelu.": "Choose the model file.",
        "Wybrany plik modelu nie istnieje.": "The selected model file does not exist.",
        "Wybrany plik klas nie istnieje.": "The selected class file does not exist.",
        "Input width i height musza byc dodatnie.": "Input width and height must be positive.",
        "Confidence musi byc w zakresie 0-1.": "Confidence must be between 0 and 1.",
        "IOU musi byc w zakresie 0-1.": "IOU must be between 0 and 1.",
        # create task dialog
        "Folder ze zdjęciami": "Image folder",
        "Dataset z etykietami": "Dataset with labels",
        "Pojedyncze zdjęcia": "Single images",
        "Plik wideo": "Video file",
        "Nie wybrano jeszcze źródła danych.": "No data source selected yet.",
        "Nazwa taska": "Task name",
        "Źródło importu": "Import source",
        "Folder z obrazami lub datasetem": "Folder with images or a dataset",
        "Wybierz zdjęcia": "Choose images",
        "Wybrane pliki wideo": "Selected video files",
        "Poprzednie": "Previous",
        "Nastepne": "Next",
        "Format datasetu": "Dataset format",
        "Zapisz co N-tą klatkę": "Save every N-th frame",
        "Utwórz task": "Create task",
        "Strona {0} z {1}": "Page {0} of {1}",
        "Brak wybranych plików wideo.": "No video files selected.",
        "Brak\nminiatury": "No\nthumbnail",
        "Usun": "Remove",
        "Wybierz pliki wideo": "Choose video files",
        "Wideo": "Video",
        "Wybierz folder ze zdjęciami": "Choose an image folder",
        "Wybierz zdjęcia do taska": "Choose images for the task",
        "Pliki wideo": "Video files",
        "Folder datasetu": "Dataset folder",
        "Foldery ze zdjęciami": "Image folders",
        "Dodaj wideo": "Add video",
        "Wyczyść wybór": "Clear selection",
        "Dodaj folder": "Add folder",
        "Dodaj zdjęcia": "Add images",
        "Wybrano {0} foldery: {1}{2}": "Selected {0} folders: {1}{2}",
        "Dodaj jeden lub więcej folderów ze zdjęciami bez etykiet.": "Add one or more folders with unlabeled images.",
        "Wybierz folder datasetu i format importu etykiet.": "Choose the dataset folder and the label import format.",
        "Wybrano {0} zdjęć: {1}{2}": "Selected {0} images: {1}{2}",
        "Dodaj pojedyncze zdjęcia do zaimportowania.": "Add single images to import.",
        " i jeszcze {0}": " and {0} more",
        "Wybrano {0} pliki wideo: {1}{2}": "Selected {0} video files: {1}{2}",
        "Dodaj jeden lub więcej plików wideo i ustaw odstęp między klatkami.": "Add one or more video files and set the frame interval.",
        "Podaj nazwę taska.": "Enter the task name.",
        "Wybierz przynajmniej jeden folder ze zdjęciami.": "Choose at least one image folder.",
        "Wybierz format datasetu do importu etykiet.": "Choose the dataset format for importing labels.",
        "Wybierz przynajmniej jedno zdjęcie.": "Choose at least one image.",
        "Wybierz przynajmniej jeden plik wideo.": "Choose at least one video file.",
        "Odstęp między klatkami musi być dodatni.": "The frame interval must be positive.",
    }
)

# ---------------------------------------------------------------------- page texts and messages from the model layer
EN.update(
    {
        # start page
        "Annotatio - narzędzie do annotacji i weryfikacji zbiorów danych wizji komputerowej.\n\n"
        "Jak zacząć:\n"
        "1. Projekty -> Nowy projekt: zdefiniuj etykiety (bbox, polygon, maska, skeleton, punkt, polilinia, klasyfikacja).\n"
        "2. W projekcie dodaj task: z folderu zdjęć, wybranych plików, klatek wideo albo importując dataset "
        "(COCO, COCO Keypoints, Pascal VOC, ImageNet, YOLO Pose).\n"
        "3. Annotuj ręcznie lub modelem (ONNX, PyTorch/Ultralytics, TensorFlow), a potem eksportuj dataset.\n"
        "4. Weryfikacja annotacji: duplikaty (CLIP), nakładające się etykiety, Model in the loop oraz walidacja keypointów "
        "(reguły strukturalne + ranking anomalii z pakietu pose_data_validation).": (
            "Annotatio - a tool for annotating and verifying computer vision datasets.\n\n"
            "Getting started:\n"
            "1. Projects -> New project: define labels (bbox, polygon, mask, skeleton, point, polyline, classification).\n"
            "2. Add a task in the project: from an image folder, selected files, video frames or by importing a dataset "
            "(COCO, COCO Keypoints, Pascal VOC, ImageNet, YOLO Pose).\n"
            "3. Annotate manually or with a model (ONNX, PyTorch/Ultralytics, TensorFlow), then export the dataset.\n"
            "4. Annotation checks: duplicates (CLIP), overlapping labels, Model in the loop and keypoint validation "
            "(structural rules + anomaly ranking from the pose_data_validation package)."
        ),
        # documentation page
        "Projekty i etykiety\n"
        "Projekt ma typ (Klasyfikacja albo Wykrywanie) i listę etykiet. Dla etykiet geometrycznych można narysować szablon "
        "na obrazie podglądowym - wtedy liczba punktów nowych annotacji jest sprawdzana (np. skeleton musi mieć tyle "
        "keypointów co szablon).\n\n"
        "Taski\n"
        "Task to zestaw obrazów: z folderów, wybranych plików, klatek wideo (co N-ta klatka) albo z importu datasetu. "
        "Taski można scalać (tylko w obrębie projektu), dzielić na równe części i przenosić między projektami. "
        "Pojedyncze zdjęcie (razem z etykietami) przeniesiesz do taska w innym projekcie przyciskiem 'Przenieś do' "
        "(lub klawiszem W) w widoku annotacji: przy pierwszym użyciu wybierasz projekt i task docelowy, potem zdjęcia "
        "trafiają tam od razu, a cel zmienia przycisk z ołówkiem obok. Usunięcie taska lub projektu nie kasuje klatek "
        "wideo ani podglądów, z których korzystają jeszcze inne taski.\n\n"
        "Annotacja modelem\n"
        "Autoadnotacja obsługuje modele ONNX, PyTorch/TorchScript/Ultralytics i TensorFlow (klasyfikacja, detekcja, pose, "
        "segmentacja). Wczytany model jest buforowany, więc annotacja całego taska nie ładuje go dla każdego obrazu. "
        "Poprzednie predykcje modelu na obrazie są zastępowane dopiero po udanej inferencji.\n\n"
        "Weryfikacja annotacji\n"
        "- Grupy podobieństwa (CLIP): wyszukiwanie duplikatów i prawie identycznych obrazów.\n"
        "- Nakładające się etykiety: konflikty geometrii na jednym obrazie.\n"
        "- Model in the loop: dwuetapowy trening YOLO i ranking obrazów z największym błędem predykcji.\n"
        "- Walidacja keypointów (etykiety Skeleton):\n"
        "  1) reguły strukturalne - zła liczba keypointów, współrzędne poza obrazem lub NaN, wszystkie punkty ukryte, "
        "nakładające się keypointy, zapadnięty szkielet, zdublowana adnotacja, nietypowa długość odcinka (odporny z-score "
        "względem mediany całego taska);\n"
        "  2) ranking anomalii z pakietu pose_data_validation (MergedRankingEvaluator): regresja odległości między "
        "keypointami, tekstura LBP wokół keypointów w grupach podobnych obrazów (CLIP) i opcjonalnie maska segmentacji. "
        "Oznaczane są błędy reguł, anomalie odległości, keypointy poza maską i top X% rankingu.\n"
        "  Wyniki (CSV, summary.json, log) trafiają do verification_runs/keypoints_<task>_<data>. Z listy wyników można "
        "przejść do edycji obrazu i wrócić do rankingu.\n\n"
        "Pakiet pose_data_validation\n"
        "Jeśli nie jest zainstalowany w środowisku aplikacji, jest szukany w ../Validation_skeleton_klaudiusz/Skrypty/github "
        "oraz w folderze wskazanym zmienną środowiskową POSE_DATA_VALIDATION_PATH.": (
            "Projects and labels\n"
            "A project has a type (Classification or Detection) and a list of labels. For geometric labels you can draw a "
            "template on a preview image - the number of points of new annotations is then checked (e.g. a skeleton must "
            "have as many keypoints as the template).\n\n"
            "Tasks\n"
            "A task is a set of images: from folders, selected files, video frames (every N-th frame) or a dataset import. "
            "Tasks can be merged (within a project only), split into equal parts and moved between projects. "
            "A single image (with its labels) is moved to a task of another project with the 'Move to' button "
            "(or the W key) in the annotation view: on first use you choose the target project and task, afterwards images "
            "go there right away, and the pencil button next to it changes the target. Deleting a task or a project does "
            "not remove video frames or previews still used by other tasks.\n\n"
            "Annotating with a model\n"
            "Auto-labeling supports ONNX, PyTorch/TorchScript/Ultralytics and TensorFlow models (classification, detection, "
            "pose, segmentation). A loaded model is cached, so annotating a whole task does not load it for every image. "
            "Previous model predictions on an image are replaced only after a successful inference.\n\n"
            "Annotation checks\n"
            "- Similarity groups (CLIP): finding duplicates and nearly identical images.\n"
            "- Overlapping labels: geometry conflicts on one image.\n"
            "- Model in the loop: two-stage YOLO training and a ranking of images with the largest prediction error.\n"
            "- Keypoint validation (Skeleton labels):\n"
            "  1) structural rules - wrong keypoint count, coordinates outside the image or NaN, all points hidden, "
            "overlapping keypoints, collapsed skeleton, duplicated annotation, unusual segment length (robust z-score "
            "against the median of the whole task);\n"
            "  2) anomaly ranking from the pose_data_validation package (MergedRankingEvaluator): regression of distances "
            "between keypoints, LBP texture around keypoints in groups of similar images (CLIP) and optionally a "
            "segmentation mask. Rule errors, distance anomalies, keypoints outside the mask and the top X% of the ranking "
            "are flagged.\n"
            "  Results (CSV, summary.json, log) go to verification_runs/keypoints_<task>_<date>. From the result list you "
            "can open an image for editing and return to the ranking.\n\n"
            "The pose_data_validation package\n"
            "If it is not installed in the application environment, it is looked up in "
            "../Validation_skeleton_klaudiusz/Skrypty/github and in the folder set by the POSE_DATA_VALIDATION_PATH "
            "environment variable."
        ),
        "Model wybierasz w karcie 'Model autoadnotacji' w prawym panelu widoku annotacji: lista pamięta ostatnio "
        "używane modele, 'Uruchom' (lub klawisz S) uruchamia wybrany model na bieżącym zdjęciu, a 'Wybierz…' "
        "wskazuje nowy plik modelu i jego ustawienia.": (
            "You choose the model in the 'Auto-labeling model' box in the right panel of the annotation view: the list "
            "remembers recently used models, 'Run' (or the S key) runs the selected model on the current image, and "
            "'Choose…' picks a new model file and its settings."
        ),
        # info page (shortcuts and data)
        "Skróty klawiszowe w widoku taska:\n"
        "- A / D: poprzedni / następny obraz, Y / U: poprzedni / następny obraz bez etykiety\n"
        "- Enter / N: dodaj lub zapisz etykietę, C: usuń etykiety z obrazu, V: kopiuj z poprzedniego obrazu\n"
        "- H: ukryj/odkryj zaznaczony keypoint, Delete: usuń zaznaczoną etykietę\n"
        "- Ctrl+C / Ctrl+V: kopiuj / wklej zaznaczoną etykietę\n"
        "- W: przenieś zdjęcie do zapamiętanego taska, S: uruchom ostatni model na zdjęciu\n"
        "- kółko myszy: zoom, środkowy / prawy przycisk lub strzałki: przesuwanie widoku\n"
        "- edycja etykiety: rogi/punkty zmieniają kształt, środek przesuwa; Enter lub klik obok zapisuje\n\n"
        "Dane aplikacji:\n"
        "- baza SQLite: database/annotatio.sqlite\n"
        "- domyślny folder projektów: {0}\n"
        "- wyniki weryfikacji i walidacji keypointów: verification_runs/\n"
        "- treningi YOLO: model_trainings/": (
            "Keyboard shortcuts in the task view:\n"
            "- A / D: previous / next image, Y / U: previous / next image without labels\n"
            "- Enter / N: add or save a label, C: remove labels from the image, V: copy from the previous image\n"
            "- H: hide/show the selected keypoint, Delete: delete the selected label\n"
            "- Ctrl+C / Ctrl+V: copy / paste the selected label\n"
            "- W: move the image to the remembered task, S: run the last model on the image\n"
            "- mouse wheel: zoom, middle / right button or arrow keys: pan the view\n"
            "- editing a label: corners/points reshape it, the middle moves it; Enter or a click outside saves\n\n"
            "Application data:\n"
            "- SQLite database: database/annotatio.sqlite\n"
            "- default projects folder: {0}\n"
            "- check and keypoint validation results: verification_runs/\n"
            "- YOLO trainings: model_trainings/"
        ),
        # export formats
        "Pojedynczy plik annotations_coco.json z sekcjami images/categories/annotations i geometrią w stylu COCO + raw_definition.": (
            "A single annotations_coco.json file with images/categories/annotations sections and COCO-style geometry + raw_definition."
        ),
        "root/annotations_coco.json\nroot/train/images/... (opcjonalnie)\nroot/valid/images/... (opcjonalnie)\n"
        "root/test/images/... (opcjonalnie)": (
            "root/annotations_coco.json\nroot/train/images/... (optional)\nroot/valid/images/... (optional)\n"
            "root/test/images/... (optional)"
        ),
        "root/annotations.csv\nroot/train/images/... (opcjonalnie)\nroot/valid/images/... (opcjonalnie)\n"
        "root/test/images/... (opcjonalnie)": (
            "root/annotations.csv\nroot/train/images/... (optional)\nroot/valid/images/... (optional)\n"
            "root/test/images/... (optional)"
        ),
        "Płaski plik annotations.csv, jedna linia na adnotację, dobry do Excela i analiz tabelarycznych.": (
            "A flat annotations.csv file, one line per annotation, handy for Excel and tabular analysis."
        ),
        "Darknet YOLO dla bounding boxów. Tworzy obj.names, obj.data, train.txt/valid.txt i foldery obj_train_data / obj_valid_data.": (
            "Darknet YOLO for bounding boxes. Creates obj.names, obj.data, train.txt/valid.txt and the obj_train_data / obj_valid_data folders."
        ),
        "root/obj.data\nroot/obj.names\nroot/train.txt\nroot/valid.txt\nroot/obj_train_data/*.txt + obrazy\n"
        "root/obj_valid_data/*.txt + obrazy": (
            "root/obj.data\nroot/obj.names\nroot/train.txt\nroot/valid.txt\nroot/obj_train_data/*.txt + images\n"
            "root/obj_valid_data/*.txt + images"
        ),
        "Ultralytics YOLO Detection dla bounding boxów. data.yaml, listy subsetów oraz obrazy/etykiety w images/<split> i labels/<split>.": (
            "Ultralytics YOLO Detection for bounding boxes. data.yaml, subset lists and images/labels in images/<split> and labels/<split>."
        ),
        "Ultralytics YOLO Segmentation dla polygonów i masek. Każda linia etykiety zawiera klasę i kolejne punkty obrysu.": (
            "Ultralytics YOLO Segmentation for polygons and masks. Each label line holds the class and the outline points."
        ),
        "Klasyczny eksport COCO instances dla bboxów oraz segmentacji. Osobny plik annotations/instances_<split>.json dla każdego splitu.": (
            "Classic COCO instances export for bounding boxes and segmentation. A separate annotations/instances_<split>.json file for each split."
        ),
        "Eksport COCO person_keypoints dla skeletonów i punktów. Każdy split dostaje własny plik person_keypoints_<split>.json.": (
            "COCO person_keypoints export for skeletons and points. Each split gets its own person_keypoints_<split>.json file."
        ),
        "Eksport Pascal VOC XML dla projektów bbox-only. Tworzy JPEGImages, Annotations, ImageSets/Main i labelmap.txt.": (
            "Pascal VOC XML export for bbox-only projects. Creates JPEGImages, Annotations, ImageSets/Main and labelmap.txt."
        ),
        "Eksport klasyfikacyjny. Obrazy trafiają do katalogów nazwanych etykietami, a synsets.txt oraz pliki splitów opisują mapowanie klas.": (
            "Classification export. Images go to folders named after the labels; synsets.txt and the split files describe the class mapping."
        ),
        "Ultralytics YOLO Pose dla skeletonów i punktów. Linie etykiet zawierają bbox oraz sekwencję keypointów z visibility.": (
            "Ultralytics YOLO Pose for skeletons and points. Label lines hold the bbox and the keypoint sequence with visibility."
        ),
        "Brak dodatkowego opisu dla wybranego formatu.": "No further description for the selected format.",
        # services: validation and import errors
        "Wybierz obslugiwany format datasetu do importu.": "Choose a supported dataset format to import.",
        "Wskaz folder datasetu do importu.": "Choose the dataset folder to import.",
        "Wskazany folder datasetu nie istnieje.": "The selected dataset folder does not exist.",
        "Nazwa projektu nie moze byc pusta.": "The project name cannot be empty.",
        "Nieznany typ projektu.": "Unknown project type.",
        "Projekt musi miec przynajmniej jedna etykiete.": "A project must have at least one label.",
        "Nazwy etykiet w projekcie musza byc unikalne.": "Label names in a project must be unique.",
        "Nieznany typ etykiety: {0}": "Unknown label type: {0}",
        "Projekt o tej nazwie juz istnieje.": "A project with this name already exists.",
        "Nie znaleziono projektu.": "Project not found.",
        "Kazda etykieta musi miec nazwe.": "Every label needs a name.",
        "Jedna z etykiet ma nieznany typ.": "One of the labels has an unknown type.",
        "Jedna z edytowanych etykiet nie należy do tego projektu.": "One of the edited labels does not belong to this project.",
        "Nazwa taska nie moze byc pusta.": "The task name cannot be empty.",
        "Wybierz przynajmniej jeden plik wideo do importu.": "Choose at least one video file to import.",
        "Wybierz przynajmniej jeden folder ze zdjęciami do importu.": "Choose at least one image folder to import.",
        "Wskazany folder z datasetem nie istnieje: {0}": "The selected dataset folder does not exist: {0}",
        "W wybranych folderach nie ma obslugiwanych obrazow.": "The selected folders contain no supported images.",
        "Wybierz folder datasetu, zdjęcia albo plik wideo do importu.": "Choose a dataset folder, images or a video file to import.",
        "Nie udalo sie wykryc etykiet w wybranym datasecie.": "Could not detect labels in the selected dataset.",
        "Nie udalo sie wygenerowac unikalnej nazwy projektu dla importu.": "Could not generate a unique project name for the import.",
        "Nie znaleziono etykiet w plikach annotacji: {0}.": "No labels found in the annotation files: {0}.",
        "W wybranym folderze nie znaleziono plikow {0}.": "No {0} files found in the selected folder.",
        "Nie znaleziono etykiet kategorii w wybranych plikach COCO.": "No category labels found in the selected COCO files.",
        "W wybranym folderze nie znaleziono plikow Pascal VOC XML.": "No Pascal VOC XML files found in the selected folder.",
        "Nie znaleziono etykiet w annotacjach Pascal VOC.": "No labels found in the Pascal VOC annotations.",
        "Nie znaleziono etykiet ImageNet do automatycznego utworzenia projektu.": "No ImageNet labels found to create the project automatically.",
        "Plik data.yaml nie zawiera poprawnych nazw etykiet YOLO Pose.": "The data.yaml file has no valid YOLO Pose label names.",
        "Brak poprawnych obrazow do importu": "No valid images to import",
        "Nie znaleziono obrazow w wybranym datasecie.": "No images found in the selected dataset.",
        "Przygotowanie importu": "Preparing the import",
        "Nie znaleziono wybranego pliku: {0}": "The selected file was not found: {0}",
        "Plik nie jest obslugiwanym obrazem: {0}": "The file is not a supported image: {0}",
        "Wybierz przynajmniej jedno zdjęcie do importu.": "Choose at least one image to import.",
        "Wskazany plik wideo nie istnieje.": "The selected video file does not exist.",
        "Nieobslugiwany format wideo.": "Unsupported video format.",
        "Import wideo wymaga zainstalowanego pakietu opencv-python-headless.": "Video import requires the opencv-python-headless package.",
        "Nie udalo sie otworzyc pliku wideo.": "Could not open the video file.",
        "Przygotowanie importu klatek": "Preparing the frame import",
        "Nie udalo sie zapisac klatek z wideo.": "Could not save the video frames.",
        "Nie udalo sie wyciac zadnych klatek z wybranego wideo.": "Could not extract any frames from the selected video.",
        "Nie znaleziono wybranej annotacji.": "The selected annotation was not found.",
        "Wybrana annotacja nie ma powiazanej etykiety.": "The selected annotation has no label.",
        "Nie znaleziono jednej z przesuwanych annotacji.": "One of the moved annotations was not found.",
        "Jedna z przesuwanych annotacji nie ma powiazanej etykiety.": "One of the moved annotations has no label.",
        "Task znajduje się już w wybranym projekcie.": "The task is already in the selected project.",
        "Task można przenieść tylko do projektu tego samego typu.": "A task can be moved only to a project of the same type.",
        "Task zawiera niespójne dane etykiet i nie może zostać bezpiecznie przeniesiony.": (
            "The task has inconsistent label data and cannot be moved safely."
        ),
        "Projekt docelowy ma etykietę '{0}' innego typu: {1}.": "The target project has a label '{0}' of another type: {1}.",
        "Nie znaleziono zdjęcia do przeniesienia.": "The image to move was not found.",
        "Zdjęcie znajduje się już w wybranym tasku.": "The image is already in the selected task.",
        "Zdjęcie można przenieść tylko do projektu tego samego typu.": "An image can be moved only to a project of the same type.",
        "Zdjęcie ma niespójne dane etykiet i nie może zostać bezpiecznie przeniesione.": (
            "The image has inconsistent label data and cannot be moved safely."
        ),
        "Nie znaleziono taska.": "Task not found.",
        "Wybrany format nie jest zgodny z typem projektu i geometrią etykiet.": "The selected format does not match the project type and label geometry.",
        "Projekt nie ma taskow do eksportu.": "The project has no tasks to export.",
        "Wybierz folder docelowy eksportu.": "Choose the export target folder.",
        "Nie znaleziono plikow obrazow projektu na dysku. Przykladowa brakujaca sciezka:\n{0}": (
            "The project's image files were not found on disk. An example of a missing path:\n{0}"
        ),
        "Projekt nie ma obrazow do eksportu.": "The project has no images to export.",
        "Nieznany format eksportu.": "Unknown export format.",
        "Nie znaleziono wybranej etykiety.": "The selected label was not found.",
        "Import formatu '{0}' nie jest obslugiwany.": "Importing the '{0}' format is not supported.",
        "W wybranym folderze nie znaleziono plikow .json z annotacjami COCO-like w katalogu glownym ani w train, valid i test.": (
            "No COCO-like annotation .json files found in the selected folder, its root or train, valid and test."
        ),
        "W wybranym folderze nie znaleziono plikow instances_<split>.json.": "No instances_<split>.json files found in the selected folder.",
        "W wybranym folderze nie znaleziono plikow person_keypoints_<split>.json.": (
            "No person_keypoints_<split>.json files found in the selected folder."
        ),
        "Nie znaleziono danych ImageNet do importu.": "No ImageNet data found to import.",
        "W wybranym folderze nie znaleziono wpisow YOLO Pose do importu.": "No YOLO Pose entries found in the selected folder.",
        "W wybranym folderze nie znaleziono pliku data.yaml dla datasetu YOLO Pose.": "No data.yaml file for a YOLO Pose dataset found in the selected folder.",
        "Plik data.yaml nie zawiera mapowania klas 'names' dla YOLO Pose.": "The data.yaml file has no 'names' class mapping for YOLO Pose.",
        "Eksport wymaga zainstalowanego Pillow do odczytu rozmiarow obrazow.": "Export requires Pillow to read image sizes.",
        "Nie znaleziono pliku podgladowego: {0}": "Preview file not found: {0}",
        # services: model inference errors
        "Wybrany tryb inferencji modelu nie jest obslugiwany.": "The selected inference mode is not supported.",
        "Inferencja modelu wymaga zainstalowanego pakietu opencv-python-headless.": "Model inference requires the opencv-python-headless package.",
        "Nie znaleziono aktualnie annotowanego obrazu.": "The image being annotated was not found.",
        "Nie znaleziono wybranego pliku modelu.": "The selected model file was not found.",
        "Dla plikow .onnx dostepna jest tylko implementacja ONNX / OpenCV DNN.": "Only the ONNX / OpenCV DNN implementation is available for .onnx files.",
        "Dla modeli TensorFlow dostepna jest tylko implementacja TensorFlow.": "Only the TensorFlow implementation is available for TensorFlow models.",
        "Implementacja ONNX / OpenCV DNN ani TensorFlow nie obsluguja plikow .pt/.pth/.ts/.jit/.ckpt.": (
            "Neither the ONNX / OpenCV DNN nor the TensorFlow implementation supports .pt/.pth/.ts/.jit/.ckpt files."
        ),
        "Aktualny projekt nie wspiera wybranego trybu inferencji modelu.": "The current project does not support the selected inference mode.",
        "Rozmiar wejścia modelu musi być dodatni.": "The model input size must be positive.",
        "Nie udalo sie wczytac aktualnego obrazu do inferencji modelu.": "Could not load the current image for model inference.",
        "Obslugiwane sa pliki modeli: .onnx, .pt, .pth, .ckpt, .ts, .jit, .torchscript, .h5, .keras, .tflite oraz katalog SavedModel.": (
            "Supported model files: .onnx, .pt, .pth, .ckpt, .ts, .jit, .torchscript, .h5, .keras, .tflite and a SavedModel folder."
        ),
        "Nie znaleziono pliku klas modelu.": "The model class file was not found.",
        "Plik klas modelu jest pusty.": "The model class file is empty.",
        "Plik klas modelu zawiera etykiety, ktorych nie ma w projekcie. Otrzymano: {0}.": (
            "The model class file contains labels that are not in the project. Got: {0}."
        ),
        "Model zwrocil indeks klasy {0}, ktorego nie ma w pliku klas.": "The model returned class index {0}, which is not in the class file.",
        "Model zwrocil indeks klasy spoza zakresu etykiet projektu. Otrzymano: {0}. Oczekiwano: 0..{1}.": (
            "The model returned a class index outside the project labels. Got: {0}. Expected: 0..{1}."
        ),
        "Model klasyfikacyjny nie zwrocil zadnych wynikow.": "The classification model returned no results.",
        "Model detekcyjny zwrocil nieobslugiwany format wynikow.": "The detection model returned an unsupported result format.",
        "Model detekcyjny nie zwrocil poprawnych bboxow.": "The detection model returned no valid bounding boxes.",
        "Model YOLO Pose zwrocil nieobslugiwany format wynikow.": "The YOLO Pose model returned an unsupported result format.",
        "Model YOLO Pose zwrocil {0} keypointow, ale etykieta '{1}' oczekuje {2}.": "The YOLO Pose model returned {0} keypoints, but label '{1}' expects {2}.",
        "Model .pt zwrocil {0} keypointow, ale etykieta '{1}' oczekuje {2}.": "The .pt model returned {0} keypoints, but label '{1}' expects {2}.",
        "Model TensorFlow zwrocil {0} keypointow, ale etykieta '{1}' oczekuje {2}.": "The TensorFlow model returned {0} keypoints, but label '{1}' expects {2}.",
        "Model .pt nie zwrocil wynikow klasyfikacji.": "The .pt model returned no classification results.",
        "Model .pt nie zwrocil zadnych wynikow klasyfikacji.": "The .pt model returned no classification results.",
        "Model TensorFlow nie zwrocil zadnych wynikow klasyfikacji.": "The TensorFlow model returned no classification results.",
        "Obsluga modeli TensorFlow wymaga zainstalowanego pakietu tensorflow.": "TensorFlow models require the tensorflow package.",
        "Nie udalo sie uruchomic modelu TensorFlow. {0}": "Could not run the TensorFlow model. {0}",
        "Model TFLite nie zwrocil zadnych wynikow.": "The TFLite model returned no results.",
        "Obsluga modeli .pt wymaga zainstalowanego pakietu torch.": ".pt models require the torch package.",
        "Nieznana implementacja modelu: {0}.": "Unknown model implementation: {0}.",
        "Model Ultralytics nie zwrocil zadnych wynikow.": "The Ultralytics model returned no results.",
        "Model nie zwrocil zadnych predykcji.": "The model returned no predictions.",
        "Model nie zwrocil map segmentacji.": "The model returned no segmentation maps.",
        "Model zwrocil nieobslugiwany format map segmentacji.": "The model returned an unsupported segmentation map format.",
        "Model zwrocil nieobslugiwany indeks klasy {0}.": "The model returned an unsupported class index {0}.",
        # labels checks service: YOLO training, CLIP duplicates, model in the loop
        "Trenowanie YOLO wymaga pakietu ultralytics.": "YOLO training requires the ultralytics package.",
        "Wybierz przynajmniej jeden task do treningu.": "Choose at least one task for training.",
        "Liczba epok i batch size muszą być dodatnie, a rozmiar obrazu co najmniej 32.": (
            "The number of epochs and the batch size must be positive, and the image size at least 32."
        ),
        "Udział danych walidacyjnych musi mieścić się w zakresie 1-99%.": "The share of validation data must be between 1 and 99%.",
        "CUDA nie jest dostępna w bieżącym interpreterze PyTorch.": "CUDA is not available in the current PyTorch interpreter.",
        "Wybrane taski muszą należeć do tego samego projektu.": "The selected tasks must belong to the same project.",
        "Pominięto obraz: {0} (plik nie istnieje lub nie jest dostępny)": "Skipped image: {0} (the file does not exist or is not accessible)",
        "Wybrane taski muszą zawierać co najmniej dwa dostępne obrazy. Pominięte ścieżki ({0}):\n{1}": (
            "The selected tasks must contain at least two accessible images. Skipped paths ({0}):\n{1}"
        ),
        "Pominięto obraz: {0} ({1})": "Skipped image: {0} ({1})",
        "Po pominięciu niedostępnych obrazów pozostało mniej niż dwa pliki do treningu. Pominięte ścieżki ({0}):\n{1}": (
            "After skipping inaccessible images fewer than two files are left for training. Skipped paths ({0}):\n{1}"
        ),
        "Przygotowano {0} obrazów. Pominięto niedostępne: {1}.": "Prepared {0} images. Skipped inaccessible: {1}.",
        "Uruchamianie treningu YOLO.": "Starting YOLO training.",
        "Zapisano wytrenowany model: {0}": "Saved the trained model: {0}",
        "Wyszukiwanie duplikatow CLIP wymaga pakietu open-clip-torch, PyTorch i Pillow.": (
            "CLIP duplicate search requires the open-clip-torch, PyTorch and Pillow packages."
        ),
        "Prog podobienstwa CLIP musi byc w zakresie 0-1.": "The CLIP similarity threshold must be between 0 and 1.",
        "Wyszukiwanie duplikatów zostało anulowane.": "The duplicate search was cancelled.",
        "Ładowanie CLIP ViT-B-32 na urządzeniu {0}...": "Loading CLIP ViT-B-32 on device {0}...",
        "Wczytano {0}/{1} embeddingów z cache.": "Loaded {0}/{1} embeddings from the cache.",
        "Batch {0}/{1} | {2} obrazu/s | ETA {3} s | {4}": "Batch {0}/{1} | {2} images/s | ETA {3} s | {4}",
        "Wektorowe porównywanie embeddingów obrazów...": "Comparing image embeddings (vectorized)...",
        "Porównano {0}/{1} embeddingów | {2} obrazu/s | ETA {3} s": "Compared {0}/{1} embeddings | {2} images/s | ETA {3} s",
        "Przygotowano {0}/{1} grup duplikatów.": "Prepared {0}/{1} duplicate groups.",
        "Weryfikacja Model in the loop wymaga pakietu ultralytics.": "The Model in the loop check requires the ultralytics package.",
        "Liczba epok w obu etapach musi byc dodatnia.": "The number of epochs in both stages must be positive.",
        "Procent odrzucanych probek musi byc w zakresie 0-99.": "The percentage of rejected samples must be between 0 and 99.",
        "Task nie zawiera obrazow.": "The task has no images.",
        "Model in the loop obsluguje taski bbox-only albo Skeleton/Point-only.": "Model in the loop supports bbox-only or Skeleton/Point-only tasks.",
        "Nie znaleziono dostepnych plikow obrazow w tasku.": "No accessible image files found in the task.",
        "Trening etapu 1": "Stage 1 training",
        "Trening etapu 2": "Stage 2 training",
        "nieznane GPU": "unknown GPU",
        "Trening zakonczyl sie bez pliku wag last.pt w: {0}": "Training finished without a last.pt weights file in: {0}",
        "walidacja -> {0}": "validation -> {0}",
        "Urządzenie: {0} | obrazy: {1}": "Device: {0} | images: {1}",
        "{0} | czas epoki: {1} s": "{0} | epoch time: {1} s",
        "Czas epoki: {0} s": "Epoch time: {0} s",
        # keypoint validation service
        "Reguły strukturalne": "Structural rules",
        "Eksport zbioru YOLO Pose": "YOLO Pose dataset export",
        "Wczytywanie zbioru do walidacji": "Loading the dataset for validation",
        "Przygotowanie próbek": "Preparing samples",
        "Odległości: trening modeli regresji": "Distances: training regression models",
        "Odległości: wykrywanie anomalii": "Distances: anomaly detection",
        "LBP: embeddingi CLIP": "LBP: CLIP embeddings",
        "LBP: anomalie tekstury wokół keypointów": "LBP: texture anomalies around keypoints",
        "Segmentacja: maski obiektów": "Segmentation: object masks",
        "Segmentacja: keypointy względem masek": "Segmentation: keypoints against masks",
        "Segmentacja: modele odległości od krawędzi": "Segmentation: edge distance models",
        "Zapisywanie raportu": "Saving the report",
        "Pakiet pose_data_validation wymaga modułu '{0}'. Zainstaluj go w środowisku aplikacji: pip install {1}": (
            "The pose_data_validation package requires the '{0}' module. Install it in the application environment: pip install {1}"
        ),
        "Nie znaleziono pakietu pose_data_validation. Zainstaluj go (pip install -e <repozytorium SKELETON-DATA-VALIDATION-TOOL>) "
        "albo ustaw zmienną środowiskową {0} na folder zawierający katalog pose_data_validation. Sprawdzone ścieżki: {1}.": (
            "The pose_data_validation package was not found. Install it (pip install -e <SKELETON-DATA-VALIDATION-TOOL repository>) "
            "or set the {0} environment variable to a folder containing the pose_data_validation directory. Checked paths: {1}."
        ),
        "Nie udało się zaimportować pakietu pose_data_validation: {0}": "Could not import the pose_data_validation package: {0}",
        "Wybrana etykieta nie należy do projektu tego taska.": "The selected label does not belong to this task's project.",
        "Walidacja keypointów obsługuje etykiety typu Skeleton.": "Keypoint validation supports Skeleton labels.",
        "Ranking ML wyłączony w opcjach.": "ML ranking is disabled in the options.",
        "Za mało poprawnych adnotacji do rankingu ML ({0}; potrzeba co najmniej {1}).": (
            "Too few valid annotations for the ML ranking ({0}; at least {1} needed)."
        ),
        "Ranking ML nie powiódł się: {0}": "The ML ranking failed: {0}",
        "Brak pliku obrazu na dysku.": "The image file is missing on disk.",
        "Adnotacja nie zawiera listy punktów.": "The annotation has no point list.",
        "Liczba keypointów: {0}, oczekiwano {1}.": "Keypoint count: {0}, expected {1}.",
        "Nieprawidłowe współrzędne (brak / NaN) keypointów: {0}": "Invalid (missing / NaN) keypoint coordinates: {0}",
        "Keypointy poza obrazem: {0}": "Keypoints outside the image: {0}",
        "Wszystkie keypointy są oznaczone jako ukryte.": "All keypoints are marked as hidden.",
        "Tylko jeden widoczny keypoint - za mało do analizy odległości.": "Only one visible keypoint - too few for the distance analysis.",
        "Keypointy w tym samym miejscu: {0}": "Keypoints at the same position: {0}",
        "Wszystkie widoczne keypointy są skupione w jednym miejscu.": "All visible keypoints are gathered in one place.",
        "Zdublowana adnotacja - pokrywa się z adnotacją #{0} na tym obrazie.": "Duplicated annotation - it overlaps annotation #{0} on this image.",
        "Nietypowo {0} odcinek {1}-{2} (odchylenie {3} MAD).": "Unusually {0} segment {1}-{2} (deviation {3} MAD).",
        "długi": "long",
        "krótki": "short",
        "Suma wag rankingu musi być dodatnia.": "The sum of the ranking weights must be positive.",
        "Odczyt obrazów i etykiet...": "Reading images and labels...",
        "Pakiet nie zwrócił rankingu dla tego zbioru.": "The package returned no ranking for this dataset.",
        "Ranking ML: {0} adnotacji | anomalie odległości (>95. percentyl): {1} | poza maską: {2}.": (
            "ML ranking: {0} annotations | distance anomalies (>95th percentile): {1} | outside mask: {2}."
        ),
        "keypointy poza maską": "keypoints outside mask",
        "anomalia odległości": "distance anomaly",
        "tekstura LBP": "LBP texture",
        "top {0}% rankingu": "top {0}% of the ranking",
        "LBP: brak grup podobnych obrazów większych niż 10 (CLIP, próg 0.95) - ten sygnał nie wpłynął na ranking.": (
            "LBP: no groups of similar images larger than 10 (CLIP, threshold 0.95) - this signal did not affect the ranking."
        ),
        "brak dostępnych plików": "no accessible files",
        # The summary above followed by the LBP note in one line.
        "Ranking ML: {0} adnotacji | anomalie odległości (>95. percentyl): {1} | poza maską: {2}. "
        "LBP: brak grup podobnych obrazów większych niż 10 (CLIP, próg 0.95) - ten sygnał nie wpłynął na ranking.": (
            "ML ranking: {0} annotations | distance anomalies (>95th percentile): {1} | outside mask: {2}. "
            "LBP: no groups of similar images larger than 10 (CLIP, threshold 0.95) - this signal did not affect the ranking."
        ),
    }
)

# ---------------------------------------------------------------------- titles and assembled pieces
EN.update(
    {
        "Import datasetu": "Import dataset",
        "Eksport datasetu": "Export dataset",
        # "{1}{2}" with a " i jeszcze N" suffix: spelled out so the suffix is translated too.
        "Wybrano {0} foldery: {1} i jeszcze {2}": "Selected {0} folders: {1} and {2} more",
        "Wybrano {0} zdjęć: {1} i jeszcze {2}": "Selected {0} images: {1} and {2} more",
        "Wybrano {0} pliki wideo: {1} i jeszcze {2}": "Selected {0} video files: {1} and {2} more",
        "odległości #{0}, najgorszy odcinek {1}-{2}": "distances #{0}, worst segment {1}-{2}",
    }
)

# ---------------------------------------------------------------------- model-layer errors built from sentences
# gui.i18n translates an unknown line sentence by sentence, so these pieces cover the assembled messages.
EN.update(
    {
        "Otrzymano: {0}.": "Got: {0}.",
        "Oczekiwano: {0}.": "Expected: {0}.",
        "co najmniej {0}": "at least {0}",
        "co najmniej jedna etykieta projektu": "at least one project label",
        "jedna z nazw projektu: {0}": "one of the project names: {0}",
        "geometria typu {0}": "geometry of type {0}",
        "slownik z punktami": "a dictionary with points",
        "lista punktow": "a list of points",
        "annotacje z keypointami": "annotations with keypoints",
        "brak keypointow": "no keypoints",
        "co najmniej 1 keypoint": "at least 1 keypoint",
        "raw_definition dla typu {0}": "raw_definition for type {0}",
        "Skeleton albo Point": "Skeleton or Point",
        "pusty slownik": "empty dictionary",
        "Nie znaleziono pliku obrazu dla wpisu '{0}' w datasecie.": "No image file found for entry '{0}' in the dataset.",
        "Import COCO nie obsluguje typu etykiety '{0}'.": "COCO import does not support label type '{0}'.",
        "Nie znaleziono etykiety projektu odpowiadajacej nazwie z datasetu.": "No project label matches the name from the dataset.",
        "Szablon etykiety '{0}' ma nieprawidlowy format punktow.": "The template of label '{0}' has an invalid point format.",
        "Nieprawidlowy wpis YOLO Pose w {0}:{1}.": "Invalid YOLO Pose entry in {0}:{1}.",
        "Nieprawidlowe wartosci YOLO Pose w {0}:{1}.": "Invalid YOLO Pose values in {0}:{1}.",
        "Wpis YOLO Pose w {0}:{1} ma nieprawidlowa liczbe wartosci.": "The YOLO Pose entry in {0}:{1} has an invalid number of values.",
        "Klasa {0} z {1}:{2} nie istnieje w data.yaml.": "Class {0} from {1}:{2} does not exist in data.yaml.",
        "Import YOLO Pose nie moze uzyc etykiety '{0}' z {1}:{2}.": "YOLO Pose import cannot use label '{0}' from {1}:{2}.",
        "Nieprawidlowa liczba keypointow w {0}:{1} dla etykiety '{2}'.": "Invalid number of keypoints in {0}:{1} for label '{2}'.",
        "Nie udalo sie ustalic liczby keypointow dla etykiety '{0}'.": "Could not determine the keypoint count for label '{0}'.",
        "Brakuje bbox dla etykiety '{0}'.": "Missing bbox for label '{0}'.",
        "Brakuje segmentacji dla etykiety '{0}'.": "Missing segmentation for label '{0}'.",
        "Segmentacja dla etykiety '{0}' jest nieprawidlowa.": "The segmentation of label '{0}' is invalid.",
        "Format COCO bez keypointow nie zawiera danych dla etykiety '{0}'.": "The COCO format without keypoints has no data for label '{0}'.",
        "Brakuje keypointow dla etykiety '{0}'.": "Missing keypoints for label '{0}'.",
        "Brakuje geometrii dla etykiety '{0}'.": "Missing geometry for label '{0}'.",
        "Brakuje geometrii dla etykiety '{0}' w COCO-like JSON.": "Missing geometry for label '{0}' in COCO-like JSON.",
        "Nieprawidlowy format geometrii annotacji dla etykiety '{0}'.": "Invalid annotation geometry format for label '{0}'.",
        "Typ geometrii annotacji nie zgadza sie z typem etykiety '{0}'.": "The annotation geometry type does not match the type of label '{0}'.",
        "Punkt {0} etykiety '{1}' nie ma wspolrzednych x/y.": "Point {0} of label '{1}' has no x/y coordinates.",
        "Punkt {0} etykiety '{1}' ma nieliczbowe wspolrzedne.": "Point {0} of label '{1}' has non-numeric coordinates.",
        "Punkt {0} etykiety '{1}' ma nieskonczone lub puste (NaN) wspolrzedne.": "Point {0} of label '{1}' has infinite or empty (NaN) coordinates.",
        "Nieprawidlowa liczba punktow dla etykiety '{0}'.": "Invalid number of points for label '{0}'.",
        "Nieprawidlowa liczba keypointow dla etykiety '{0}'.": "Invalid number of keypoints for label '{0}'.",
        "Import Pascal VOC nie moze uzyc etykiety '{0}'.": "Pascal VOC import cannot use label '{0}'.",
        "Import ImageNet nie moze uzyc etykiety '{0}'.": "ImageNet import cannot use label '{0}'.",
        "Nie znaleziono klasy o indeksie {0} w synsets.txt.": "No class with index {0} in synsets.txt.",
        "Nieprawidlowy wpis ImageNet: {0}": "Invalid ImageNet entry: {0}",
        "ImageNet wymaga dokladnie jednej etykiety klasyfikacyjnej na obraz: {0}": "ImageNet requires exactly one classification label per image: {0}",
        "Model YOLO Pose nie zwrocil oczekiwanej liczby kolumn dla bboxow, klas i keypointow.": (
            "The YOLO Pose model did not return the expected number of columns for boxes, classes and keypoints."
        ),
        "Nie udalo sie ustalic liczby keypointow z wyjscia modelu YOLO Pose. "
        "Sprawdz czy model zwraca bbox, klasy i keypointy w formacie Ultralytics.": (
            "Could not determine the keypoint count from the YOLO Pose model output. "
            "Check that the model returns boxes, classes and keypoints in the Ultralytics format."
        ),
        "Model YOLO Segmentation nie ma zdefiniowanych wyjsc inferencji.": "The YOLO Segmentation model has no inference outputs defined.",
        "Model YOLO Segmentation nie zwrocil oczekiwanych wyjsc detekcji i masek.": (
            "The YOLO Segmentation model did not return the expected detection and mask outputs."
        ),
        "Model YOLO Segmentation zwrocil nieprawidlowy tensor prototypow maski.": "The YOLO Segmentation model returned an invalid mask prototype tensor.",
        "Model YOLO Segmentation zwrocil nieobslugiwany tensor detekcji.": "The YOLO Segmentation model returned an unsupported detection tensor.",
        "Model YOLO Segmentation nie zwrocil wymaganych kolumn bbox + klasy + maski.": (
            "The YOLO Segmentation model did not return the required bbox + class + mask columns."
        ),
        "Model TFLite nie ma zdefiniowanych wejsc inferencji.": "The TFLite model has no inference inputs defined.",
        "Nie udalo sie uruchomic modelu .pt/.pth/.ts.": "Could not run the .pt/.pth/.ts model.",
        "Sprobuj TorchScript, zgodnego modelu PyTorch albo modelu Ultralytics.": "Try TorchScript, a compatible PyTorch model or an Ultralytics model.",
        "Nie udalo sie uruchomic modelu jako {0}.": "Could not run the model as {0}.",
        "plik nie zawiera uruchamialnego modelu.": "the file contains no runnable model.",
        "plik nie zawiera uruchamialnego modelu TensorFlow.": "the file contains no runnable TensorFlow model.",
        "katalog SavedModel nie udostepnia uruchamialnej sygnatury inferencyjnej.": "the SavedModel folder exposes no runnable inference signature.",
        "pakiet ultralytics nie jest zainstalowany.": "the ultralytics package is not installed.",
        "Model .pt nie zwrocil boxow w formacie detection. Oczekiwano slownika z kluczem 'boxes' o ksztalcie [N,4+]. "
        "Szczegoly wyjscia: {0}": (
            "The .pt model returned no boxes in the detection format. Expected a dictionary with a 'boxes' key of shape [N,4+]. "
            "Output details: {0}"
        ),
        "Model TensorFlow nie zwrocil boxow w formacie detection. Oczekiwano slownika z kluczem 'boxes' o ksztalcie [N,4+]. "
        "Szczegoly wyjscia: {0}": (
            "The TensorFlow model returned no boxes in the detection format. Expected a dictionary with a 'boxes' key of shape [N,4+]. "
            "Output details: {0}"
        ),
        "Model .pt nie zwrocil keypointow dla trybu pose. Oczekiwano slownika z kluczem 'keypoints'. Szczegoly wyjscia: {0}": (
            "The .pt model returned no keypoints for the pose mode. Expected a dictionary with a 'keypoints' key. Output details: {0}"
        ),
        "Model TensorFlow nie zwrocil keypointow dla trybu pose. Oczekiwano slownika z kluczem 'keypoints'. Szczegoly wyjscia: {0}": (
            "The TensorFlow model returned no keypoints for the pose mode. Expected a dictionary with a 'keypoints' key. Output details: {0}"
        ),
        "Model .pt zwrocil nieobslugiwany format keypointow. Oczekiwano tensora [N,K,2+] lub [1,N,K,2+]. Otrzymano: {0}": (
            "The .pt model returned an unsupported keypoint format. Expected a [N,K,2+] or [1,N,K,2+] tensor. Got: {0}"
        ),
        "Model TensorFlow zwrocil nieobslugiwany format keypointow. Oczekiwano tensora [N,K,2+] lub [1,N,K,2+]. Otrzymano: {0}": (
            "The TensorFlow model returned an unsupported keypoint format. Expected a [N,K,2+] or [1,N,K,2+] tensor. Got: {0}"
        ),
        "Model .pt nie zwrocil obslugiwanego slownika predykcji. Aplikacja oczekuje: dict albo listy/tuple zawierajacej dict. "
        "Rzeczywiste wyjscie modelu: {0}": (
            "The .pt model returned no supported prediction dictionary. The application expects a dict or a list/tuple containing a dict. "
            "Actual model output: {0}"
        ),
        "Model TensorFlow nie zwrocil obslugiwanego slownika predykcji. Aplikacja oczekuje: dict albo listy/tuple zawierajacej dict. "
        "Rzeczywiste wyjscie modelu: {0}": (
            "The TensorFlow model returned no supported prediction dictionary. The application expects a dict or a list/tuple containing a dict. "
            "Actual model output: {0}"
        ),
        "Model TensorFlow nie zwrocil rozpoznanego slownika predykcji dla detection/pose/segmentation. Dostepne klucze: {0}": (
            "The TensorFlow model returned no recognized prediction dictionary for detection/pose/segmentation. Available keys: {0}"
        ),
    }
)

EN.update(
    {
        # ------------------------------------------------------------------ loading screen, background operations
        "Anulowanie...": "Cancelling...",
        "Pliki źródłowe pozostają na dysku.": "The source files stay on the disk.",
        "Usuwanie obrazów z taska...": "Removing images from the task...",
        "Usuwanie obrazów z taska: {0} / {1}": "Removing images from the task: {0} / {1}",
        "Nie ma obrazów do usunięcia.": "There are no images to remove.",
        "Usunięto z taska obrazy: {0}.": "Images removed from the task: {0}.",
        "Usuwanie zaznaczonych obrazów": "Removing the selected images",
        "Usunąć zaznaczone obrazy ({0}) z taska wraz z ich adnotacjami?\n\nPliki źródłowe pozostaną na dysku.": (
            "Remove the selected images ({0}) from the task together with their annotations?\n\nThe source files stay on the disk."
        ),
        "Usuwanie duplikatów z wielu grup": "Removing duplicates from many groups",
        "Czas: {0}": "Time: {0}",
        "Postęp: {0} / {1} ({2}%)": "Progress: {0} / {1} ({2}%)",
        "Usuwanie projektu z bazy danych": "Removing the project from the database",
        "Sprawdzanie plików używanych przez inne projekty": "Checking files used by other projects",
        "Usuwanie taska z bazy danych": "Removing the task from the database",
        "Wyszukiwanie plików do usunięcia": "Finding files to delete",
        "Usuwanie plików": "Deleting files",
        "Wyszukiwanie plików do skopiowania": "Finding files to copy",
        "Kopiowanie plików taska": "Copying the task's files",
        "Zapisywanie zmian w bazie danych": "Saving the changes in the database",
        "Zapisywanie opisu projektu": "Saving the project description",
        "Wyszukiwanie obrazów: {0}": "Searching for images: {0}",
        "Zbieranie obrazów projektu": "Collecting the project's images",
        "Zapisywanie eksportu": "Writing the export",
        "Wczytywanie adnotacji datasetu": "Reading the dataset annotations",
        "Część {0} / {1}": "Part {0} / {1}",
        "Wyszukiwanie nakładających się etykiet...": "Searching for overlapping labels...",
        "Zapisywanie zmian projektu...": "Saving the project changes...",
        "Tworzenie taska i dodawanie obrazów...": "Creating the task and adding images...",
        "Usuwanie projektu źródłowego {0}/{1}": "Removing source project {0}/{1}",
        "Scalanie przerwane. Scalone projekty: {0}/{1}.\n\n{2}": "Merge interrupted. Merged projects: {0}/{1}.\n\n{2}",
        "Rozpoczynanie scalania taskow...": "Starting the task merge...",
        "Scalanie taska {0}/{1}: {2}": "Merging task {0}/{1}: {2}",
        "Scalone taski: {0} / {1}": "Merged tasks: {0} / {1}",
        "Usuwanie taska źródłowego {0}/{1}": "Removing source task {0}/{1}",
        "Dzielenie taska na {0} części...": "Splitting the task into {0} parts...",
        "Ładowanie modelu...": "Loading the model...",
        "Przerwano autolabeling po {0} z {1} obrazow. Dodano {2} annotacji z modelu.": (
            "Auto-labeling stopped after {0} of {1} images. {2} annotations added by the model."
        ),
        # ------------------------------------------------------------------ annotation page, tool rail
        "NARZĘDZIA": "TOOLS",
        "ADNOTACJA": "ANNOTATION",
        "ZDJĘCIE": "IMAGE",
        "MODEL": "MODEL",
        "Rozwiń narzędzia": "Expand tools",
        "Zwiń narzędzia": "Collapse tools",
        "Zmień cel przenoszenia": "Change move target",
        "Dopasuj obraz do okna (100%)": "Fit the image to the window (100%)",
        # ------------------------------------------------------------------ verification page
        "OBRAZY": "IMAGES",
        "ETYKIETY": "LABELS",
        "Analiza położenia etykiet": "Label position analysis",
        "Etykiety poza obrazem, zdegenerowane i zdublowane oraz nietypowe położenie, rozmiar i proporcje "
        "w obrębie każdej klasy (z mapą rozkładu położeń).": (
            "Labels outside the image, degenerate and duplicated labels, and unusual position, size and proportions "
            "within each class (with a map of the positions)."
        ),
        # ------------------------------------------------------------------ similarity groups
        "Największe grupy najpierw": "Largest groups first",
        "Najmniejsze grupy najpierw": "Smallest groups first",
        "Najbardziej podobne najpierw": "Most similar first",
        "Kolejność wykrycia": "Detection order",
        "Zdjęć w grupie: od": "Images in group: from",
        "do": "to",
        "(puste = bez limitu)": "(empty = no limit)",
        "Sortuj:": "Sort:",
        "Filtruj": "Filter",
        "Wyczyść filtr": "Clear filter",
        "Zaznacz duplikaty w widocznych grupach": "Select duplicates in the shown groups",
        "Wyczyść zaznaczenie": "Clear selection",
        "Usuń zaznaczone": "Remove selected",
        "Usuń duplikaty z widocznych grup (zostaw po 1)": "Remove duplicates from the shown groups (keep 1 each)",
        "Zaznacza wszystkie obrazy poza pierwszym w każdej grupie spełniającej filtr.": (
            "Selects all images except the first one in every group matching the filter."
        ),
        "Usuwa zaznaczone obrazy z taska (pliki zostają na dysku). Kliknij miniaturę, aby ją zaznaczyć.": (
            "Removes the selected images from the task (the files stay on the disk). Click a thumbnail to select it."
        ),
        "Zaznaczone do usunięcia: {0}": "Selected for removal: {0}",
        "Kliknij miniatury, aby zaznaczyć zdjęcia do usunięcia.": "Click thumbnails to select images for removal.",
        "Grupa {0}  ·  {1} obrazów  ·  min. CLIP {2}": "Group {0}  ·  {1} images  ·  min. CLIP {2}",
        "Zaznacz duplikaty": "Select duplicates",
        "Zaznacz grupę": "Select group",
        "Zaznacz wszystkie obrazy grupy poza pierwszym": "Select all images of the group except the first one",
        "Zaznacz / odznacz wszystkie obrazy grupy": "Select / deselect all images of the group",
        "Pokaż więcej (+{0})": "Show more (+{0})",
        "Pokaż wszystkie ({0})": "Show all ({0})",
        "Ukryte: {0}": "Hidden: {0}",
        "Brak grup spełniających filtr.": "No groups match the filter.",
        "CLIP {0}  ·  pierwszy w grupie": "CLIP {0}  ·  first in group",
        "Do usunięcia": "To remove",
        "Otwórz zdjęcie (dwuklik na miniaturze)": "Open the image (double-click the thumbnail)",
        "Usuń to zdjęcie z taska": "Remove this image from the task",
        "Grupy podobnych obrazów: {0} z {1}  ·  obrazy: {2}  ·  próg CLIP {3}": (
            "Groups of similar images: {0} of {1}  ·  images: {2}  ·  CLIP threshold {3}"
        ),
        "Grupy podobieństwa": "Similarity groups",
        # ------------------------------------------------------------------ label position analysis
        "Przygotowanie analizy...": "Preparing the analysis...",
        "Położenie, rozmiar i proporcje etykiet w obrębie każdej klasy.": "Position, size and proportions of the labels within each class.",
        "Odczyt rozmiarów obrazów": "Reading image sizes",
        "Odczyt rozmiarów obrazów: {0} / {1}": "Reading image sizes: {0} / {1}",
        "Analiza położenia etykiet: {0} / {1}": "Label position analysis: {0} / {1}",
        "Wyszukiwanie zdublowanych etykiet": "Searching for duplicated labels",
        "Wyszukiwanie zdublowanych etykiet: {0} / {1}": "Searching for duplicated labels: {0} / {1}",
        "Statystyki klas etykiet": "Label class statistics",
        "Statystyki klas etykiet: {0} / {1}": "Label class statistics: {0} / {1}",
        "Statystyki klas etykiet: {0} / {1} - {2}": "Label class statistics: {0} / {1} - {2}",
        "Etykieta nie ma żadnego poprawnego, widocznego punktu.": "The label has no valid visible point.",
        "Nieprawidłowe współrzędne punktów: {0}.": "Invalid point coordinates: {0}.",
        "Etykieta wychodzi poza obraz: {0} z {1} punktów, do {2}% rozmiaru obrazu.": (
            "The label reaches outside the image: {0} of {1} points, up to {2}% of the image size."
        ),
        "Polilinia o zerowej długości (wszystkie punkty w jednym miejscu).": "Zero-length polyline (all points in one place).",
        "Zdegenerowana etykieta: {0} x {1} px (prawie zerowa szerokość lub wysokość).": (
            "Degenerate label: {0} x {1} px (almost zero width or height)."
        ),
        "Etykieta powierzchniowa ma tylko jeden punkt.": "The area label has only one point.",
        "Prawdopodobny duplikat: druga etykieta '{0}' na tym obrazie ({1}).": "Probable duplicate: another '{0}' label on this image ({1}).",
        "w tym samym miejscu": "in the same place",
        "Nietypowe położenie dla klasy '{0}': środek ({1}, {2}), typowo ({3}, {4}); odchylenie {5}.": (
            "Unusual position for class '{0}': centre ({1}, {2}), typically ({3}, {4}); deviation {5}."
        ),
        "Nietypowo {0} etykieta dla klasy '{1}': {2} mediany pola ({3} x {4} px); odchylenie {5}.": (
            "Unusually {0} label for class '{1}': {2} of the median area ({3} x {4} px); deviation {5}."
        ),
        "duża": "large",
        "mała": "small",
        "Nietypowe proporcje dla klasy '{0}': szer./wys. = {1}, typowo {2}; odchylenie {3}.": (
            "Unusual proportions for class '{0}': width/height = {1}, typically {2}; deviation {3}."
        ),
        "  Grupy można filtrować po liczbie zdjęć i sortować, zdjęcia zaznaczać kliknięciem miniatury i usuwać razem, "
        "a z otwartego zdjęcia przycisk 'Powrót do wyników' wraca do grup.": (
            "  Groups can be filtered by the number of images and sorted, images selected by clicking their thumbnails and "
            "removed together; on an opened image 'Back to results' returns to the groups."
        ),
        "- Analiza położenia etykiet: etykiety poza obrazem, zdegenerowane i zdublowane oraz nietypowe położenie, "
        "rozmiar i proporcje w obrębie klasy (odporny z-score: mediana i MAD), z mapą gęstości położeń każdej klasy; "
        "kliknięcie punktu na mapie otwiera etykietę w edytorze.": (
            "- Label position analysis: labels outside the image, degenerate and duplicated labels, and unusual position, "
            "size and proportions within a class (robust z-score: median and MAD), with a density map of the positions of "
            "every class; clicking a point on the map opens the label in the editor."
        ),
        "Wszystkie problemy": "All issues",
        "Tylko błędy": "Errors only",
        "Poza obrazem": "Outside the image",
        "Zdegenerowane / bez punktów": "Degenerate / without points",
        "Duplikaty": "Duplicates",
        "Nietypowe położenie": "Unusual position",
        "Nietypowy rozmiar": "Unusual size",
        "Nietypowe proporcje": "Unusual proportions",
        "Analiza położenia etykiet | adnotacje: {0} | oznaczone: {1} (błędy: {2}, ostrzeżenia: {3})": (
            "Label position analysis | annotations: {0} | flagged: {1} (errors: {2}, warnings: {3})"
        ),
        "Klasy: {0}  ·  obrazy z etykietami: {1} / {2}  ·  bez geometrii (klasyfikacja): {3}"
        "  ·  statystyki położenia od {4} etykiet w klasie": (
            "Classes: {0}  ·  images with labels: {1} / {2}  ·  without geometry (classification): {3}"
            "  ·  position statistics from {4} labels per class"
        ),
        "Analizuj ponownie": "Analyse again",
        "Etykiety: {0}  ·  oznaczone: {1}": "Labels: {0}  ·  flagged: {1}",
        "Typowy środek: ({0}, {1})": "Typical centre: ({0}, {1})",
        "Mediana rozmiaru: {0} x {1} px": "Median size: {0} x {1} px",
        "Przy krawędzi obrazu: {0}": "At the image border: {0}",
        "Za mało etykiet na statystyki klasy": "Too few labels for class statistics",
        "Brak etykiet z geometrią do analizy.": "No labels with geometry to analyse.",
        "Wszystkie klasy": "All classes",
        "Gęstość środków": "Centre density",
        "Pokrycie obszaru": "Area coverage",
        "Pokaż wszystkie etykiety": "Show all labels",
        "Każda etykieta klasy jako punkt; kliknięcie punktu otwiera ją w edytorze.": (
            "Every label of the class as a dot; clicking a dot opens the label in the editor."
        ),
        "Mapa położeń: {0}": "Position map: {0}",
        "Kliknij, aby otworzyć etykietę w edytorze.": "Click to open the label in the editor.",
        "Wybierz klasę, aby zobaczyć jej typowy obszar.": "Select a class to see its typical area.",
        "Na mapie: oznaczone {0}": "On the map: flagged {0}",
        "wszystkie etykiety {0}": "all labels {0}",
        "(co {0}. z {1})": "(1 in {0} of {1})",
        "rzadko": "rare",
        "często": "frequent",
        "błąd": "error",
        "ostrzeżenie": "warning",
        "etykieta": "label",
        "typowy obszar środków (25-75%)": "typical area of the centres (25-75%)",
        "Klasa": "Class",
        "Etykiety": "Labels",
        "Oznaczone": "Flagged",
        "Przy krawędzi": "At the border",
        "Klasa:": "Class:",
        "Problem:": "Issue:",
        "Pozycje: {0} z {1}": "Items: {0} of {1}",
        "Brak etykiet spełniających filtr.": "No labels match the filter.",
        "Nie znaleziono problemów z położeniem etykiet.": "No label position problems found.",
        "UWAGA": "WARNING",
    }
)

# ---------------------------------------------------------------------- labels of a dataset (rename / delete)
EN.update(
    {
        "Etykiety w zbiorze": "Dataset labels",
        "Zmień nazwę lub usuń etykietę w całym projekcie albo w jednym tasku": (
            "Rename or delete a label in the whole project or in one task"
        ),
        "Zmień nazwę lub usuń etykietę w tym tasku albo w całym projekcie": (
            "Rename or delete a label in this task or in the whole project"
        ),
        "Najpierw otwórz projekt.": "Open a project first.",
        "Cały projekt": "Whole project",
        "Zakres": "Scope",
        "Zamknij": "Close",
        "Zapisz": "Save",
        "Zmień nazwę (F2)": "Rename (F2)",
        "Usuń (Delete)": "Delete (Delete)",
        "Etykiety: {0}  ·  adnotacje: {1}": "Labels: {0}  ·  annotations: {1}",
        "Zmiana nazwy obejmuje cały projekt; nazwa innej etykiety tego samego typu łączy obie etykiety. "
        "Usunięcie kasuje etykietę z projektu razem ze wszystkimi jej adnotacjami.": (
            "Renaming applies to the whole project; the name of another label of the same type merges both labels. "
            "Deleting removes the label from the project together with all its annotations."
        ),
        "Zmiany obejmują tylko ten task: zmiana nazwy przepina jego adnotacje na etykietę o podanej nazwie "
        "(istniejącą albo nową), a usunięcie kasuje adnotacje etykiety w tym tasku. Etykieta zostaje w projekcie.": (
            "Changes apply to this task only: renaming moves its annotations to the label with the given name "
            "(an existing or a new one) and deleting removes the label's annotations in this task. "
            "The label stays in the project."
        ),
        "Zmień nazwę etykiety": "Rename label",
        "Zmiana nazwy etykiety": "Renaming a label",
        "Nowa nazwa etykiety '{0}' ({1})": "New name of the label '{0}' ({1})",
        "Wybierz istniejącą etykietę z listy, aby przepiąć na nią adnotacje z tego taska.": (
            "Choose an existing label from the list to move this task's annotations to it."
        ),
        "Wybierz istniejącą etykietę z listy, aby połączyć z nią tę etykietę.": (
            "Choose an existing label from the list to merge this label into it."
        ),
        "Projekt nie ma innych etykiet tego typu, z którymi można połączyć tę etykietę.": (
            "The project has no other labels of this type to merge this label with."
        ),
        "Łączenie etykiet": "Merging labels",
        "Etykieta '{0}' już istnieje. Połączyć z nią etykietę '{1}'?\n\n"
        "Adnotacje do przepięcia: {2}. Etykieta '{1}' zostanie usunięta z projektu.": (
            "The label '{0}' already exists. Merge the label '{1}' into it?\n\n"
            "Annotations to move: {2}. The label '{1}' will be removed from the project."
        ),
        "Przepiąć adnotacje etykiety '{0}' w tasku '{1}' na istniejącą etykietę '{2}'?\n\nAdnotacje do przepięcia: {3}.": (
            "Move the annotations of the label '{0}' in the task '{1}' to the existing label '{2}'?\n\nAnnotations to move: {3}."
        ),
        "Połączono '{0}' z etykietą '{1}'. Przepięte adnotacje: {2}.": "Merged '{0}' into the label '{1}'. Annotations moved: {2}.",
        "Dodano etykietę '{0}' i przepięto na nią adnotacje z taska: {1}.": (
            "Added the label '{0}' and moved the task's annotations to it: {1}."
        ),
        "Zmieniono nazwę etykiety '{0}' na '{1}'. Adnotacje: {2}.": "Renamed the label '{0}' to '{1}'. Annotations: {2}.",
        "Usuwanie etykiety": "Deleting a label",
        "Projekt musi mieć przynajmniej jedną etykietę.": "A project must have at least one label.",
        "Usunąć etykietę '{0}' z projektu?\n\n"
        "Zostaną usunięte wszystkie jej adnotacje: {1} (obrazy: {2}). Tej operacji nie można cofnąć.": (
            "Delete the label '{0}' from the project?\n\n"
            "All its annotations will be deleted: {1} (images: {2}). This cannot be undone."
        ),
        "Usunąć adnotacje etykiety '{0}' z taska '{1}'?\n\n"
        "Adnotacje do usunięcia: {2} (obrazy: {3}). Etykieta pozostanie w projekcie. Tej operacji nie można cofnąć.": (
            "Delete the annotations of the label '{0}' from the task '{1}'?\n\n"
            "Annotations to delete: {2} (images: {3}). The label stays in the project. This cannot be undone."
        ),
        "Usunięto etykietę '{0}' i jej adnotacje: {1}.": "Deleted the label '{0}' and its annotations: {1}.",
        "Usunięto adnotacje etykiety '{0}' z taska: {1}.": "Deleted the annotations of the label '{0}' from the task: {1}.",
        "Etykieta '{0}' nie ma adnotacji w wybranym tasku.": "The label '{0}' has no annotations in the selected task.",
        "Nie znaleziono taska w projekcie.": "The task was not found in the project.",
        "Nie znaleziono etykiety w projekcie.": "The label was not found in the project.",
        "Nie znaleziono etykiety docelowej w projekcie.": "The target label was not found in the project.",
        "Etykieta docelowa musi być inna niż źródłowa.": "The target label must differ from the source label.",
        "Podaj dokładnie jedną etykietę docelową.": "Give exactly one target label.",
        "Nazwa etykiety nie może być pusta.": "The label name cannot be empty.",
        "Nowa nazwa jest taka sama jak obecna.": "The new name is the same as the current one.",
        "Etykieta '{0}' ma typ {1}, a '{2}' typ {3}. Połączyć można tylko etykiety tego samego typu.": (
            "The label '{0}' is of type {1} and '{2}' of type {3}. Only labels of the same type can be merged."
        ),
        "Etykiety '{0}' i '{1}' mają różną liczbę keypointów ({2} i {3}).": (
            "The labels '{0}' and '{1}' have a different number of keypoints ({2} and {3})."
        ),
    }
)

# YOLO training in segments (pause and resume).
EN.update(
    {
        "Wznów trening": "Resume training",
        "Kontynuuj wstrzymany trening YOLO (kolejny etap epok)": "Continue a paused YOLO training (the next segment of epochs)",
        "Trenuj etapami (przerwa po każdym etapie)": "Train in segments (pause after each segment)",
        "Epok w etapie": "Epochs per segment",
        "Po każdym etapie trening zatrzymuje się, zapisuje stan na dysku i zwalnia RAM/VRAM. "
        "Kolejny etap uruchomisz od razu albo później przyciskiem „Wznów trening”.": (
            "After each segment the training stops, saves its state to disk and frees RAM/VRAM. "
            "Run the next segment right away or later with “Resume training”."
        ),
        "Podaj dodatnią liczbę epok w etapie.": "Enter a positive number of epochs per segment.",
        "Wznów trening YOLO": "Resume YOLO training",
        "Wstrzymane treningi YOLO": "Paused YOLO trainings",
        "Trening wznawia się od ostatniej zapisanej epoki, z tym samym zbiorem danych, liczbą epok "
        "i harmonogramem uczenia. Przerwany = aplikacja zamknęła się albo wystąpił błąd w trakcie etapu.": (
            "A training resumes from its last saved epoch, with the same dataset, number of epochs "
            "and learning rate schedule. Interrupted = the application closed or an error occurred during a segment."
        ),
        "Epoki": "Epochs",
        "Stan": "Status",
        "Ostatnia zmiana": "Last change",
        "Epok w tym etapie": "Epochs in this segment",
        "Porzuć trening": "Discard training",
        "Wznów": "Resume",
        "wstrzymany": "paused",
        "przerwany": "interrupted",
        "Wagi startowe: {0} | rozmiar obrazu: {1} | pozostało epok: {2}\nFolder: {3}": (
            "Initial weights: {0} | image size: {1} | epochs left: {2}\nFolder: {3}"
        ),
        "Porzucić trening projektu „{0}” ({1}/{2} epok)?\n\n"
        "Zostanie usunięty tylko checkpoint do wznowienia. Wytrenowane dotąd modele (last.pt, best.pt), "
        "dataset i wyniki zostają w folderze:\n{3}": (
            "Discard the training of the project “{0}” ({1}/{2} epochs)?\n\n"
            "Only the checkpoint for resuming is deleted. The models trained so far (last.pt, best.pt), "
            "the dataset and the results stay in the folder:\n{3}"
        ),
        "Wybierz trening do wznowienia.": "Choose a training to resume.",
        "Podaj dodatnią liczbę epok w etapie i batch size.": "Enter a positive number of epochs per segment and batch size.",
        "Trening etapami: {0} epok w etapie (łącznie {1}).": "Training in segments: {0} epochs per segment ({1} in total).",
        "Trening YOLO jest już w toku. Poczekaj na jego zakończenie.": "A YOLO training is already running. Wait for it to finish.",
        "Trening można wznowić od ostatniej ukończonej epoki przyciskiem „Wznów trening” "
        "(np. z mniejszym batch size, jeśli zabrakło pamięci).": (
            "The training can be resumed from its last finished epoch with “Resume training” "
            "(e.g. with a smaller batch size if memory ran out)."
        ),
        "Etap zakończony: wykonano {0} z {1} epok.\n\n"
        "Model pośredni (można go już używać):\n{2}\n\n"
        "Uruchomić teraz kolejny etap (epoki {3}-{4})?\n\n"
        "Po wybraniu „Nie” trening czeka zapisany na dysku, a pamięć RAM i VRAM jest zwolniona. "
        "Wrócisz do niego przyciskiem „Wznów trening”, także po ponownym uruchomieniu aplikacji.": (
            "Segment finished: {0} of {1} epochs done.\n\n"
            "Intermediate model (already usable):\n{2}\n\n"
            "Run the next segment (epochs {3}-{4}) now?\n\n"
            "With “No” the training waits saved on disk, and RAM and VRAM are freed. "
            "Come back to it with “Resume training”, also after restarting the application."
        ),
        "Wznowienie treningu: {0}": "Resuming training: {0}",
        "Etap: epoki {0}-{1} z {2}.": "Segment: epochs {0}-{1} of {2}.",
        "Brak wstrzymanych treningów YOLO.\n\n"
        "Trening etapami włączysz opcją „Trenuj etapami” w oknie „Trenuj YOLO” albo „Dotrenuj YOLO”.": (
            "There are no paused YOLO trainings.\n\n"
            "Turn on training in segments with the “Train in segments” option in “Train YOLO” or “Fine-tune YOLO”."
        ),
        "Liczba epok w etapie nie może być ujemna.": "The number of epochs per segment cannot be negative.",
        "Nie znaleziono zapisanego treningu w: {0}": "No saved training found in: {0}",
        "Ten trening jest zakończony albo porzucony - nie można go wznowić.": (
            "This training is finished or discarded - it cannot be resumed."
        ),
        "Ten trening ma już wykonane wszystkie epoki.": "This training has already completed all its epochs.",
        "Brak checkpointu do wznowienia treningu w: {0}": "No checkpoint to resume the training from in: {0}",
        "Batch size musi być dodatni.": "The batch size must be positive.",
        "Wznawianie treningu YOLO od epoki {0} z {1}.": "Resuming YOLO training from epoch {0} of {1}.",
        "Etap zakończony: {0}/{1} epok. Model pośredni: {2}": "Segment finished: {0}/{1} epochs. Intermediate model: {2}",
    }
)
