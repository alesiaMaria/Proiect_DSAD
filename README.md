# Proiect DSAD – Analiza genurilor muzicale Spotify (ACP + LDA)

## 1. Obiectivul proiectului

Ne-am propus să aflăm dacă **genurile muzicale se pot deosebi doar din caracteristicile audio ale melodiilor**: energie, dansabilitate, acustică, tempo etc.

Am folosit două metode:
- **ACP (Analiza în Componente Principale)**: reduce cele 9 variabile audio la câteva componente și arată structura datelor, fără să cunoască genurile.
- **LDA (Analiza Discriminantă Liniară)**: învață din date să recunoască genul unei melodii și verifică cât de bine reușește.

## 2. Setul de date

- **Sursă:** [Spotify Tracks Dataset (Hugging Face)](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset), fișierul `dataset.csv`
- **Dimensiune inițială:** 114.000 de melodii × 20 de coloane, 114 genuri (câte ~1.000 de melodii fiecare)

**Variabile folosite (9, toate numerice continue):**

| Variabilă | Ce măsoară |
|---|---|
| danceability | cât de potrivită e melodia pentru dans (0–1) |
| energy | intensitate și activitate (0–1) |
| loudness | volumul mediu (decibeli) |
| speechiness | prezența textului vorbit (0–1) |
| acousticness | cât de acustică e melodia (0–1) |
| instrumentalness | lipsa vocii (0–1) |
| liveness | probabilitatea unei înregistrări live (0–1) |
| valence | cât de „veselă” sună melodia (0–1) |
| tempo | ritmul (bătăi pe minut) |

**Variabila țintă (pentru LDA):** `track_genre`

**Coloane excluse:**
- text sau ID (`track_id`, `artists`, `album_name`, `track_name`), care nu sunt măsurători
- `key`, `mode`, `time_signature`, `explicit`: sunt **coduri** (categorii scrise ca numere), nu măsurători continue
- `popularity`, `duration_ms`: nu descriu sunetul melodiei

## 3. Structura repository-ului

```
Proiect_DSAD/
├── data_in/
│   └── dataset.csv               # setul de date original
├── data_out/                     # tabele cu rezultate
│   ├── date_curate.csv
│   ├── statistici_descriptive.csv
│   ├── medii_pe_gen.csv
│   ├── matrice_corelatie.csv
│   ├── varianta.csv
│   ├── scoruri.csv
│   ├── corelatii_factoriale.csv
│   ├── matrice_confuzie.csv
│   ├── acuratete_pe_clase.csv
│   └── predictii_test.csv
├── graphics/                     # grafice
├── main.py                       # tot codul, pe pași numerotați
└── README.md
```

**Rulare:** `python main.py`. Pachete necesare: `pandas`, `numpy`, `scikit-learn`, `matplotlib`.

## 4. Curățarea și pregătirea datelor

| Pas | Ce am făcut | Rezultat |
|---|---|---|
| Valori lipsă | 3 valori lipsă (artist, album, titlu), toate pe același rând. Le-am completat cu funcția `nan_replace_df`: media pentru coloanele numerice, valoarea cea mai frecventă pentru cele de text. | 0 valori lipsă |
| Rânduri duplicate | 450 de rânduri complet identice, eliminate | 113.550 de rânduri |
| Selecția genurilor | Am păstrat 4 genuri reprezentative și diferite muzical: **pop, rock, classical, hip-hop** | 3.917 melodii |
| Melodii cu mai multe genuri | Aceeași melodie (`track_id`) apărea la două genuri. Am eliminat **toate** aparițiile acestor melodii, pentru că au o clasă ambiguă. | **3.694 de melodii** |
| Selecția variabilelor | Cele 9 variabile audio + genul | 3.694 × 10 |

**De ce doar 4 genuri?** Multe dintre cele 114 genuri se suprapun (de exemplu rock / alt-rock / hard-rock, sau acoustic / folk / singer-songwriter). Pe toate genurile, LDA atinge doar ~17% acuratețe, iar rezultatele (o matrice de confuzie de 114 × 114, 113 axe) nu s-ar putea interpreta.

**Distribuția finală pe genuri:** rock 991, classical 932, hip-hop 887, pop 884. Clasele sunt **echilibrate**.

**Standardizare:** variabilele au unități diferite (majoritatea între 0 și 1, `loudness` între −42 și 0 dB, `tempo` între 36 și 214 BPM). Pentru ACP le-am standardizat (media 0, abaterea standard 1), altfel `tempo` ar fi dominat analiza doar pentru că are valori mari.

## 5. Statistici descriptive

Media variabilelor pe gen (`data_out/medii_pe_gen.csv`):

| Gen | danceability | energy | loudness | speechiness | acousticness | instrumentalness | liveness | valence | tempo |
|---|---|---|---|---|---|---|---|---|---|
| classical | 0.38 | 0.20 | −19.97 | 0.05 | 0.92 | 0.61 | 0.17 | 0.38 | 108.0 |
| hip-hop | 0.74 | 0.69 | −5.93 | 0.13 | 0.19 | 0.01 | 0.20 | 0.56 | 116.8 |
| pop | 0.62 | 0.60 | −7.02 | 0.08 | 0.36 | 0.01 | 0.16 | 0.51 | 121.5 |
| rock | 0.54 | 0.68 | −6.66 | 0.05 | 0.21 | 0.02 | 0.17 | 0.54 | 126.4 |

**Observații:**
- **classical** e acustic, instrumental, încet și cu energie mică, foarte diferit de celelalte genuri.
- **hip-hop** e cel mai dansabil și are cel mai mult text vorbit.
- **rock** are energie mare și cel mai rapid tempo.
- **pop și rock** au valori foarte apropiate.
- `liveness` e aproape la fel la toate genurile.

## 6. Analiza în Componente Principale (ACP)

### 6.1 Matricea de corelație

![Matricea de corelatie](graphics/matrice_corelatie.png)

Cele mai puternice legături:
- `energy` – `loudness`: **+0.86**
- `energy` – `acousticness`: **−0.82**
- `loudness` – `instrumentalness`: **−0.79**

Variabilele sunt puternic corelate, deci ACP are sens: mai multe variabile „spun același lucru” și pot fi reunite în componente.

**Teste care confirmă că ACP e potrivită pentru aceste date:**

| Test | Rezultat | Prag | Concluzie |
|---|---|---|---|
| Bartlett (sfericitate) | χ² = 17169.4, p ≈ 0 | p < 0.05 | Variabilele sunt corelate, deci ACP are sens |
| KMO (total) | 0.786 | > 0.6 | Datele sunt potrivite pentru ACP |

### 6.2 Varianța explicată și numărul de componente

| Componentă | Varianță | Procent cumulat |
|---|---|---|
| C1 | 4.10 | 45.59% |
| C2 | 1.05 | 57.30% |
| C3 | 1.02 | 68.67% |
| C4 | 0.96 | 79.31% |
| C5 | 0.80 | 88.21% |
| C6–C9 | < 0.40 | 100% |

![Varianta](graphics/varianta.png)

| Criteriu | Număr de componente |
|---|---|
| Kaiser (varianța > 1) | **3** |
| Cattell (cotul graficului) | **3** |
| Procent cumulat > 80% | 5 |

**Am păstrat 3 componente**, care explică **68.7%** din informație. Kaiser și Cattell sunt de acord, iar C4 și C5 au varianța sub 1 (explică mai puțin decât o singură variabilă inițială).

### 6.3 Interpretarea componentelor

Corelațiile factoriale (`data_out/corelatii_factoriale.csv`):

| Variabilă | C1 | C2 | C3 |
|---|---|---|---|
| danceability | **0.72** | −0.46 | −0.16 |
| energy | **0.91** | 0.15 | 0.01 |
| loudness | **0.90** | 0.13 | −0.05 |
| speechiness | 0.35 | **−0.58** | 0.35 |
| acousticness | **−0.86** | −0.13 | 0.04 |
| instrumentalness | **−0.82** | −0.12 | 0.08 |
| liveness | 0.14 | 0.05 | **0.91** |
| valence | 0.55 | −0.20 | −0.06 |
| tempo | 0.27 | **0.62** | 0.15 |

- **C1 (45.6%): „energic vs. acustic”.** Energia, volumul și dansabilitatea se opun acusticii și caracterului instrumental.
- **C2 (11.7%): „tempo vs. text vorbit”.** Tempo-ul se opune textului vorbit și dansabilității.
- **C3 (11.4%): „înregistrare live”.** E dată aproape numai de `liveness`.

![Cercul corelatiilor](graphics/cerc_corelatii.png)

### 6.4 Melodiile în spațiul componentelor

![Scoruri C1 C2](graphics/scoruri_C1_C2.png)

Deși ACP **nu știe** genurile, **classical** formează un grup separat pe C1. Hip-hop tinde spre zona cu mult text vorbit (C2 negativ), iar **pop și rock se amestecă**.

## 7. Analiza Discriminantă Liniară (LDA)

### 7.1 Metodologie
- Împărțirea datelor: **70% antrenare** (2.585 de melodii), **30% testare** (1.109 melodii)
- `stratify=y`: aceeași proporție a genurilor în ambele seturi
- `random_state=42`: rezultate reproductibile
- Probabilitățile a priori (`priors_`): classical 0.252, hip-hop 0.240, pop 0.239, rock 0.268

### 7.2 Acuratețea modelului

| Set | Acuratețe |
|---|---|
| Antrenare | 67.9% |
| **Testare** | **68.1%** |
| Ghicit la întâmplare (4 clase) | 25% |

- Modelul e de aproape **3 ori mai bun** decât ghicitul la întâmplare.
- Acuratețea pe antrenare ≈ acuratețea pe testare, deci **nu există overfitting**. Modelul se comportă la fel pe melodii pe care nu le-a văzut.

### 7.3 Matricea de confuzie

Rânduri = genul real, coloane = genul prezis:

| | classical | hip-hop | pop | rock |
|---|---|---|---|---|
| **classical** | **240** | 1 | 25 | 14 |
| **hip-hop** | 0 | **185** | 43 | 38 |
| **pop** | 0 | 66 | **118** | 81 |
| **rock** | 3 | 22 | 61 | **212** |

![Matricea de confuzie](graphics/matrice_confuzie.png)

**Acuratețea pe genuri:**

| Gen | Acuratețe |
|---|---|
| classical | **85.7%** |
| rock | 71.1% |
| hip-hop | 69.5% |
| pop | **44.5%** |

- **classical** e recunoscut cel mai bine. Nicio melodie hip-hop sau pop n-a fost confundată cu el.
- **pop** e cel mai greu de recunoscut: 81 de melodii pop au fost luate drept rock și 66 drept hip-hop.

### 7.4 Axele discriminante

Cu 4 genuri există **3 axe discriminante** (numărul de clase − 1):

| Axă | Putere de discriminare |
|---|---|
| Z1 | **87.5%** |
| Z2 | 10.8% |
| Z3 | 1.6% |

Centrele genurilor:

| Gen | Z1 | Z2 |
|---|---|---|
| classical | −3.33 | −0.11 |
| hip-hop | 1.50 | −0.91 |
| pop | 0.77 | 0.10 |
| rock | 0.93 | 0.84 |

![Axe discriminante](graphics/axe_discriminante.png)

![Distributia pe Z1](graphics/distributie_Z1.png)

- **Z1** desparte **classical** (−3.3) de celelalte genuri (0.8–1.5).
- **Z2** desparte **hip-hop** (jos) de **rock** (sus).
- **Pop** stă **la mijloc**, între hip-hop și rock, de aceea e confundat cu amândouă.

## 8. Concluzii

1. **Genurile muzicale se pot deosebi parțial doar din caracteristicile audio.** LDA atinge **68% acuratețe** pe melodii noi, față de 25% la întâmplare, fără overfitting. Testele Bartlett și KMO confirmă că datele sunt potrivite pentru ACP.
2. **ACP și LDA ajung la aceleași concluzii:**
   - **classical** e complet diferit (acustic, instrumental, încet): e separat în ACP și recunoscut în 86% din cazuri la LDA.
   - **hip-hop** se distinge prin text vorbit și dansabilitate.
   - **rock** se distinge prin energie și tempo.
   - **pop** e genul „de mijloc”: are valori medii la toate caracteristicile și e confundat cu rock și hip-hop.
3. **Cea mai importantă dimensiune a muzicii** (C1 la ACP și Z1 la LDA) e opoziția **energic/zgomotos vs. acustic/instrumental**. Ea explică 45.6% din variația datelor și 87.5% din diferențele dintre genuri.
4. **Limite:** pop-ul e definit mai mult de popularitate și de context (artist, perioadă, marketing) decât de sunet, de aceea caracteristicile audio nu îl pot recunoaște bine. Un model mai complex sau variabile suplimentare (versuri, artist) ar putea îmbunătăți rezultatele.
