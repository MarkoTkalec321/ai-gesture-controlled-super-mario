# AI Gesture Controlled Super Mario

## Opis projekta

Cilj projekta je razvoj sustava koji omogućuje upravljanje Super Mario igrom pomoću gesti ruke putem web kamere.

Sustav koristi MediaPipe za detekciju ruke i izdvajanje njezinih karakterističnih točaka, dok vlastiti model strojnog učenja prepoznaje geste i pretvara ih u naredbe za upravljanje igrom.

Projekt je izrađen u Pythonu, a AI sustav integriran je u postojeću Super Mario igru temeljenu na biblioteci Pygame.

## Korištene tehnologije

- **Python** – glavni programski jezik
    
- **Pygame** – pokretanje i upravljanje igrom
    
- **OpenCV** – dohvaćanje i obrada slike s web kamere
    
- **MediaPipe Hands** – detekcija ruke i izdvajanje 21 landmark točke
    
- **NumPy** – obrada i normalizacija podataka
    
- **Pandas** – priprema i učitavanje skupa podataka
    
- **Scikit-learn** – treniranje i evaluacija modela
    
- **Joblib** – spremanje i učitavanje istreniranog modela
    
- **Matplotlib** – vizualizacija rezultata evaluacije

## Upravljanje gestama

Sustav prepoznaje tri geste:

|Gesta|Naredba u igri|
|---|---|
|Otvoreni dlan|Kretanje ulijevo|
|Stisnuta šaka|Kretanje udesno|
|Palac prema gore|Skok|

Postojeće upravljanje tipkovnicom zadržano je kao alternativni način upravljanja.

## Prikupljanje i priprema podataka

Podaci su prikupljeni vlastitom web kamerom pomoću skripte `ai/collect_gestures.py`.

MediaPipe Hands detektira 21 točku na ruci. Za svaku točku koriste se tri koordinate (x, y, z), što daje ukupno 63 značajke po uzorku.

Koordinate se normaliziraju u odnosu na zapešće i veličinu ruke kako bi se smanjio utjecaj položaja i udaljenosti ruke od kamere.

Podaci su spremljeni u CSV datoteke:

- `ai/gestures.csv` – podaci korišteni za treniranje modela
    
- `ai/test_gestures.csv` – novi podaci korišteni za dodatnu evaluaciju

### Podaci za treniranje

Ukupno je prikupljeno 1068 uzoraka:

|Gesta|Broj uzoraka|
|---|---|
|LEFT|348|
|RIGHT|303|
|JUMP|417|
|**Ukupno**|**1068**|

### Podaci za dodatno testiranje

Za dodatnu evaluaciju prikupljeno je 378 novih uzoraka koji nisu korišteni tijekom treniranja:

|Gesta|Broj uzoraka|
|---|---|
|LEFT|109|
|RIGHT|130|
|JUMP|139|
|**Ukupno**|**378**|

## Model strojnog učenja

Za klasifikaciju gesti korišten je **Random Forest Classifier** iz biblioteke Scikit-learn.

Postavke modela:

- Broj stabala: 200
    
- `random_state=42`
    
- `class_weight="balanced"`

Podaci za treniranje podijeljeni su na skup za treniranje i testiranje u omjeru 80:20, uz stratificiranu podjelu.

Nakon treniranja model je spremljen u datoteku `ai/gesture_model.pkl` pomoću biblioteke Joblib.

### Obrada predikcija

Kako bi upravljanje bilo stabilnije:

- Koristi se prag pouzdanosti predikcije od 0.75.
    
- Primjenjuje se većinsko glasanje nad posljednjih pet predikcija.
    
- Obrada slike i prepoznavanje gesti izvršavaju se u zasebnoj dretvi kako bi se smanjilo opterećenje glavne petlje igre.

## Rezultati

### Rezultati nakon treniranja

Na početnom testnom skupu od 214 uzoraka model je postigao:

- Accuracy: **100 %**
    
- Precision: **100 %**
    
- Recall: **100 %**
    
- F1-score: **100 %**

Pripadajuća matrica zabune spremljena je u `ai/confusion_matrix.png`.

### Dodatna evaluacija na novim podacima

Postojeći model testiran je na dodatnih 378 uzoraka koji nisu korišteni tijekom treniranja.

Dobiveni rezultati:

- Accuracy: **100 %**
    
- Precision: **100 %**
    
- Recall: **100 %**
    
- F1-score: **100 %**
    
- Ispravno klasificirani uzorci: **378 / 378**

Matrica zabune spremljena je u `ai/evaluation_confusion_matrix.png`.

Rezultati pokazuju da je model uspješno prepoznao sve uzorke iz dodatnog testnog skupa. Ipak, testiranje je provedeno u sličnim uvjetima prikupljanja podataka, pa rezultati ne jamče jednaku točnost kod drugih korisnika, kamera ili uvjeta osvjetljenja.

## Instalacija i pokretanje

### Preduvjeti

- Python 3.12
    
- Web kamera
    
- Git

### Kloniranje repozitorija

```
git clone https://github.com/MarkoTkalec321/ai-gesture-controlled-super-mario.git
cd ai-gesture-controlled-super-mario
```

### Kreiranje virtualnog okruženja

Linux:

```
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```
python -m venv .venv
.venv\Scripts\activate
```

### Instalacija biblioteka

```
pip install -r requirements.txt
```

### Pokretanje igre

```
python main.py
```

Sustav automatski traži dostupnu web kameru i pokreće prepoznavanje gesti.

## Ponovno prikupljanje podataka i treniranje

Za prikupljanje novih uzoraka:

```
python ai/collect_gestures.py
```

Za treniranje novog modela:

```
python ai/train_model.py
```

Za testiranje modela uživo:

```
python ai/test_model.py
```

Za evaluaciju spremljenog modela na dodatnim podacima:

```
python ai/evaluate_model.py
```

## Struktura projekta

```
ai-gesture-controlled-super-mario/
│
├── ai/
│   ├── collect_gestures.py
│   ├── train_model.py
│   ├── test_model.py
│   ├── evaluate_model.py
│   ├── gesture_controller.py
│   ├── gestures.csv
│   ├── test_gestures.csv
│   ├── gesture_model.pkl
│   ├── confusion_matrix.png
│   └── evaluation_confusion_matrix.png
│
├── classes/
├── entities/
├── img/
├── levels/
├── sfx/
├── sprites/
├── traits/
│
├── main.py
├── requirements.txt
└── README.md
```

## Ograničenja i moguća poboljšanja

- Model je treniran na vlastitim uzorcima prikupljenima pomoću jedne web kamere.
    
- Potrebno je dodatno testiranje s drugim korisnicima i različitim uvjetima osvjetljenja.
    
- Prepoznavanje može biti otežano ako ruka nije jasno vidljiva kameri.
    
- U budućnosti se može proširiti broj podržanih gesti i poboljšati robusnost klasifikacije.
    

## Zahvale i izvor igre

Osnovna implementacija Super Mario igre preuzeta je iz repozitorija:

[Group32 – The Novas: Super Mario Adventure Style](https://github.com/ladeee21/Group32_The-Novas_Super-Mario-Adventure-Style)

AI sustav za prepoznavanje gesti, prikupljanje podataka, treniranje modela i integraciju upravljanja gestama samostalno je razvijen u sklopu završnog projekta.