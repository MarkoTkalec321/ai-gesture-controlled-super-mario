# AI Gesture-Controlled Super Mario

Projekt završnog rada za AI Centar Lipik. Cilj projekta je upravljanje igrom Super Mario pomoću gesti ruke prepoznatih putem web kamere i modela strojnog učenja.

## Opis projekta

U ovom projektu razvijeno je rješenje koje omogućuje upravljanje likom u igri Super Mario pomoću pokreta i gesti ruke. Umjesto isključivog korištenja tipkovnice, korisnik može upravljati likom ispred web kamere.

Za detekciju ruke i izdvajanje njezinih karakterističnih točaka koristi se MediaPipe Hands, dok se za klasifikaciju gesti koristi vlastiti model strojnog učenja temeljen na algoritmu Random Forest.

Projekt je implementiran u Pythonu, a igra koristi biblioteku Pygame.

## Korištene tehnologije

- **Python** – programski jezik korišten za implementaciju projekta.
    
- **Pygame** – biblioteka za izvođenje igre.
    
- **OpenCV** – dohvaćanje i obrada slike s web kamere.
    
- **MediaPipe Hands** – detekcija ruke i izdvajanje 21 karakteristične točke.
    
- **NumPy** – obrada numeričkih podataka.
    
- **Pandas** – priprema i učitavanje podataka.
    
- **Scikit-learn** – treniranje i evaluacija modela Random Forest.
    
- **Joblib** – spremanje i učitavanje istreniranog modela.


## Prepoznavanje gesti

Sustav prepoznaje tri geste koje se prevode u naredbe za upravljanje igrom:

|Gesta|Naredba|
|---|---|
|Otvoreni dlan|Kretanje ulijevo|
|Stisnuta šaka|Kretanje udesno|
|Palac prema gore|Skok|

MediaPipe izdvaja 21 točku na ruci. Za svaku točku koriste se X, Y i Z koordinate, što rezultira s ukupno 63 značajke koje se predaju klasifikacijskom modelu.

Prije klasifikacije koordinate se normaliziraju u odnosu na zapešće i veličinu ruke kako bi se smanjio utjecaj udaljenosti i položaja ruke pred kamerom.

Za stabilnije prepoznavanje koristi se prag pouzdanosti predikcije i izglađivanje rezultata pomoću većinskog glasanja nad posljednjih pet predikcija.

## Podaci i treniranje modela

Za treniranje modela prikupljeni su vlastiti podaci pomoću web kamere. Svaki uzorak sadrži 63 značajke dobivene iz MediaPipe detekcije ruke i oznaku pripadajuće geste.

Ukupno je prikupljeno 1068 uzoraka:

|Gesta|Broj uzoraka|
|---|---|
|JUMP|417|
|LEFT|348|
|RIGHT|303|
|**Ukupno**|**1068**|

Podaci su spremljeni u CSV datoteku `ai/gestures.csv`.

Za klasifikaciju je korišten Random Forest model s 200 stabala. Podaci su podijeljeni na skup za treniranje (80 %) i testiranje (20 %), uz stratificiranu podjelu i `random_state=42`.

Istrenirani model spremljen je u datoteku `ai/gesture_model.pkl`.

## Rezultati

Tijekom evaluacije modela na izdvojenom testnom skupu dobiveni su sljedeći rezultati:

- **Accuracy:** 100 %
    
- **Precision:** 100 % za sve tri klase
    
- **Recall:** 100 % za sve tri klase
    
- **F1-score:** 100 % za sve tri klase
    

Matrica zabune dostupna je u datoteci `ai/confusion_matrix.png`.

Napomena: navedeni rezultati odnose se na slučajnu podjelu prikupljenih uzoraka. Budući da uzorci iz iste sesije snimanja mogu biti međusobno slični, rezultati ne predstavljaju nužno jednaku točnost u svim stvarnim uvjetima korištenja.

## Pokretanje projekta

### Preduvjeti

- Python 3.12
    
- Web kamera
    
- Instalirane biblioteke navedene u `requirements.txt`
    

### Instalacija

Preporučuje se korištenje virtualnog okruženja.

```
python -m venv .venv
source .venv/bin/activate
```

Na Windows sustavu aktivacija okruženja:

```
.venv\Scripts\activate
```

Instalacija potrebnih biblioteka:

```
pip install -r requirements.txt
```

### Pokretanje igre

```
python main.py
```

Pri pokretanju se automatski traži dostupna kamera. Istrenirani model učitava se iz datoteke `ai/gesture_model.pkl`.

### Prikupljanje novih podataka i treniranje modela

Ako želite prikupiti vlastite uzorke gesti:

```
python ai/collect_gestures.py
```

Nakon prikupljanja podataka model se može ponovno istrenirati:

```
python ai/train_model.py
```

Za testiranje prepoznavanja gesti izvan igre:

```
python ai/test_model.py
```

## Kontrole

Igra zadržava mogućnost upravljanja tipkovnicom:

- **Lijeva strelica:** kretanje ulijevo
    
- **Desna strelica:** kretanje udesno
    
- **Space:** skok
    
- **Shift:** ubrzanje
    

Upravljanje gestama:

- **Otvoreni dlan:** kretanje ulijevo
    
- **Stisnuta šaka:** kretanje udesno
    
- **Palac prema gore:** skok

## Struktura projekta

```
.
├── ai/
│   ├── collect_gestures.py
│   ├── gesture_controller.py
│   ├── gesture_model.pkl
│   ├── gestures.csv
│   ├── confusion_matrix.png
│   ├── test_camera.py
│   ├── test_model.py
│   └── train_model.py
├── classes/
├── entities/
├── img/
├── levels/
├── sprites/
├── sfx/
├── traits/
├── main.py
└── requirements.txt
```

## Ograničenja i moguća poboljšanja

- Proširenje skupa podataka dodatnim uzorcima snimljenima u različitim uvjetima osvjetljenja i s različitih udaljenosti.
    
- Testiranje modela na zasebnom skupu podataka prikupljenom u drugoj sesiji snimanja.
    
- Dodavanje novih gesti i naredbi za upravljanje igrom.
    
- Poboljšanje stabilnosti prepoznavanja u zahtjevnijim uvjetima rada kamere.


## Osnova igre i zahvale

Projekt igre temelji se na postojećoj Python/Pygame implementaciji Super Mario igre:

[Group32 – The Novas: Super Mario Adventure Style](https://github.com/ladeee21/Group32_The-Novas_Super-Mario-Adventure-Style)

AI sustav za prepoznavanje gesti, prikupljanje podataka, treniranje modela i integracija upravljanja gestama razvijeni su u sklopu ovog završnog projekta.