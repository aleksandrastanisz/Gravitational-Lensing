# PROTOCOL: wpływ więzów fizycznych na uogólnianie w rekonstrukcji soczewkowania grawitacyjnego

**Wersja:** 1.0 (zamrożona), 2026-11-04

**Status:** zamrożony przed pierwszym treningiem. Każda kolejna zmiana wymaga wpisu w §13 (data, powód, wpływ).

**Zakres:** wyłącznie dane syntetyczne. Wnioski nie dotyczą danych rzeczywistych (§12).

---

## 1. Pytanie badawcze

> Czy dodanie więzów fizycznych do straty sieci rekonstruującej potencjał soczewki i źródło poprawia jakość rekonstrukcji **poza rozkładem treningowym**, i czy efekt rośnie, gdy danych treningowych jest mało?

Nie pytamy o szybkość ani o porównanie z dopasowaniem parametrycznym. Interesuje nas wyłącznie efekt więzów przy stałej architekturze, danych i budżecie treningu.

## 2. Pojęcia

**Więzy fizyczne** (człony straty, dodawane do nadzoru):

| Symbol | Definicja | Uwagi |
|---|---|---|
| `L_sup` | `relL2(źródło) + 2·relL2(α)`, gdzie `α = ∇ψ` (różnice centralne) | ψ jest nadzorowane tylko przez α, więc stała w ψ jest swobodna |
| `L_ray` | średnia odporna wartość pullu: `2c²·(√(1 + (pull/c)²) − 1)`, gdzie `pull = (I_rekonstr − I_obs)/σ̂`, `c = 10` | σ̂ szacowana z obserwacji (`noise.py`), nie z czystego obrazu; asymptotyka `pull²` dla małych wartości i `2c·\|pull\|` dla anomalii |
| `L_pos` | średnia `ReLU(−κ)²`, `κ = ½∇²ψ`, wnętrze siatki bez 2 pikseli brzegu | **κ ≥ 0 jest własnością całej rodziny danych (w tym wszystkich osi OOD A1–A6), więc więzy są poprawne, ale zgodne z generatorem** (§11); jedynym wyjątkiem jest diagnostyczna oś Kneg poza E1 (§15, pkt 4) |

**Warianty** (jedna architektura, jeden dataset, jedna procedura):

| ID | Strata | Opis |
|---|---|---|
| V0 | `L_sup` | baseline nadzorowany |
| V1 | `L_sup + λ_pos·L_pos` | tylko pozytywność |
| V2 | `L_sup + λ_ray·L_ray` | tylko spójność z ray-tracingiem |
| V3 | `L_sup + λ_ray·L_ray + λ_pos·L_pos` | pełny |

**Eksploracyjnie (nie wchodzi do hipotez, §4):** V4 = tylko `L_ray + L_pos` bez etykiet.

**Oś ogólności** to dowolna zmiana rozkładu danych testowych względem treningowych (§6).

## 3. Co jest identyfikowalne (degeneracje)

Przed interpretacją metryk przyjmujemy, że zostają swobodne:

1. **Stała w ψ.** Niewidoczna w α, κ i obrazie. Usuwamy ją w metrykach ψ.
2. **Człon liniowy ψ** (stałe przesunięcie deflekcji). Jest degeneracją z translacją źródła: błąd pozycji źródła interpretuje się razem z błędem stałej składowej α (metryka M1b).
3. **Mass-sheet** (`α → λα + (1−λ)θ` ze skalowaniem źródła). Rodzina treningowa go nie zawiera, więc sieć uczy się konwencji generatora. Nie usuwamy go w metrykach, ale zapisujemy w opisie metod jako ograniczenie.
4. **Degeneracja potencjał–źródło** przy niskim S/N. Dlatego raportujemy też metryki obrazu (M5) i nie zakładamy, że dobre dopasowanie obrazu oznacza dobre ψ.

## 4. Hipotezy

Hipotezy rozstrzygane tylko regułami z §10. Każdy wynik, także zerowy, jest raportowany.

- **H1 (główna).** V3 ma niższy błąd deflekcji w pierścieniu (M1) niż V0, zagregowany po osiach OOD (E1, §10).
- **H2 (interakcja).** Wielkość efektu z H1 rośnie, gdy maleje liczba próbek treningowych (N ∈ {500, 2000, 8000}).
- **H3 (nie-pogorszenie).** Na zbiorze w dystrybucji (ID) V3 nie jest gorszy od V0 o więcej niż 5% w M1 i M2.

Przewidywania kierunkowe, **eksploracyjne** (bez korekty wielokrotnych porównań, raportowane jako obserwacje):
- `L_ray` pomaga najbardziej przy zmianach, które nie zmieniają relacji obraz–źródło (szum, część osi parametrycznych) i może szkodzić przy niedopasowanym operatorze (A6).
- `L_pos` pomaga przy zmianach kształtu profilu i substrukturze (A2, A3).

## 5. Fizyka i dane

### 5.1 Operatory w przód
- **`A_truth`** (generuje wszystkie obserwacje): siatka 255×255 (co drugi węzeł pokrywa się z węzłem siatki 128), PSF Gaussa o FWHM 0.10″, próbkowanie `[::2]` do siatki 128×128.
- **`A_model`** (używany w `L_ray`): siatka 128×128, PSF 0.10″, interpolacja dwuliniowa.

Obserwacje nigdy nie są generowane operatorem użytym w stracie. To wyklucza *inverse crime* w ścisłym sensie. Różnica między operatorami jest jednak mała: oba używają tego samego tracera, tego samego PSF, interpolacji dwuliniowej i α z różnic centralnych próbkowanego ψ. Różnią się tylko rozdzielczością (255 kontra 128) i tym, że `A_truth` próbkuje źródło analitycznie na gęstej siatce. Ochrona jest więc słaba, a S4 (§9) mierzy, na ile wynik od niej zależy.

### 5.2 Rodzina treningowa (ID)
Siatka 128×128, `extent = 3.0″` (połowa szerokości pola, czyli ±3″; krok 47.24 mas), gain 500, szum `σ² = σ₀² + max(F,0)/gain`, `σ₀ ~ U(0.01, 0.03)` na próbkę.

| Parametr | Zakres treningowy |
|---|---|
| θ_E | 0.8-1.4 |
| q soczewki | 0.71-0.95 |
| pozycja soczewki x₀, y₀ | −0.1-0.1 |
| shear γ₁, γ₂ | −0.08-0.08 |
| kąt soczewki | 0-π |
| nachylenie profilu s | 1.0 (izotermiczny potencjał eliptyczny `ψ = θ_E·r_ell`, rdzeń 0.05; nie eliptyczny rozkład masy) |
| źródło Sérsic: amp | 0.8-1.5 |
| r_eff | 0.15-0.35 |
| n | 0.8-2.5 |
| pozycja źródła | −0.4-0.4 |
| q źródła | 0.5-0.9 |
| kąt źródła | 0-π |

Wszystkie zakresy są zapisane w `configs/prior.yaml`. Żaden skrypt nie przepisuje ich ręcznie.

### 5.3 Zbiory (skończone, zamrożone, na dysku)
Trening **nie jest generowany online**. Zbiór treningowy jest skończony, bo przy nieskończonym strumieniu danych korzyść z więzów jest z natury zaniżona.

| Zbiór | Indeksy seedów | Rozmiar | Uwagi |
|---|---|---|---|
| train | 0-7 999 | 8 000 | podzbiory zagnieżdżone: pierwsze 500, 2 000, 8 000 |
| val (ID) | 100 000-100 999 | 1 000 | jedyny zbiór do wyboru checkpointu i strojenia |
| test ID | 200 000-200 499 | 500 | |
| test OOD, oś *k*, poziom *l* | 200 000-200 499 | 500 | zbiory sparowane z test ID: ten sam seed bazowy i wektor losowań u, zmienia się tylko odwzorowanie osi |

Test automatyczny sprawdza rozłączność indeksów i odtwarzalność bitową zbiorów.

## 6. Osie uogólnienia (OOD)

Zbiory OOD są dotykane **tylko** w ostatecznej ewaluacji. Nie służą do wyboru checkpointu, strojenia ani debugowania metod.

| Oś | Zmiana | Poziomy (łagodny / umiarkowany / silny) |
|---|---|---|
| A1 parametry | ekstrapolacja jednej grupy parametrów: θ_E (w górę), q (w dół), shear γ₁ i γ₂ razem (obustronnie), pozycja źródła x i y razem (obustronnie) | wartości losowane jednostajnie z pasa o szerokości 25% / 50% / 100% szerokości zakresu, tuż za jego granicą |
| A2 profil | nachylenie `ψ = θ_E^(2−s)·r^s/s`, s ∈ [1−δ, 1+δ] | δ = 0.1 / 0.2 / 0.3 |
| A3 substruktura | dodatkowy człon Plummera o amplitudzie b przy pierścieniu (b = szczytowe ugięcie [arcsec], rdzeń a = 0.1″) | b ∈ [0.02, 0.05] / [0.05, 0.12] / [0.12, 0.25] |
| A4 źródło | 3 gaussy zamiast Sérsica | 1 poziom (stały, wchodzi do E1) |
| A5 szum | `σ₀` poza zakresem treningowym | 0.005 / 0.05 / 0.08 |
| A6 operator | A_truth z PSF 0.12″ zamiast 0.10″ (niedopasowanie do A_model) | PSF 0.12″ (umiarkowany / L1, wchodzi do E1) / 0.15″ (silny / L2) |

Dla każdej osi raportujemy krzywą dawka-odpowiedź (metryka vs poziom), a nie pojedynczy punkt.

Szczegóły generatora (`src/data/generator.py`):
- **A1:** każdy poziom losuje parametr jednostajnie z pasa o szerokości f·w tuż za granicą zakresu treningowego (f = 0.25 / 0.5 / 1.0, w = szerokość zakresu). Na osiach obustronnych stronę wyznacza bazowe losowanie danej składowej: u < 0.5 poniżej zakresu, u ≥ 0.5 powyżej. Pozostałe parametry mają wartości z test ID. A1 wchodzi do E1 jako jedna oś (§15, pkt 3).
- **A2:** normalizacja `θ_E^(2−s)` utrzymuje promień Einsteina równy θ_E dla każdego s.
- **A3:** `ψ_sub = b·a·ln(|θ − θ_s|² + a²)` z a = 0.1″, więc b jest szczytowym ugięciem perturbacji. Środek θ_s leży w odległości θ_E·U(0.6, 1.2) od środka siatki (nie od środka soczewki), pod kątem U(0, 2π).
- **A4:** trzy gaussy o amplitudzie U(0.5, 1), położeniu U(−0.4, 0.4)″ i szerokości σ U(0.08, 0.2)″. Środek źródła używany w M2 i M4b to centroid ważony strumieniem (wagi a·σ²).
- **Losowania pomocnicze** dla A2–A4 pochodzą z `np.random.SeedSequence([seed, axis_id, level])`, więc nie zużywają bazowego strumienia (u, z) i parowanie z test ID zostaje zachowane.

## 7. Modele i trening

- **Architektura (główna):** FNOLensingReconstructor (modes = 32, width = 64, pad_ratio = 0.25). Nie zmieniamy jej między wariantami.
- **Wejście i wyjście:** sieć widzi tylko `observed` (plus dwa kanały współrzędnych), bez `noise_map`. Wyjście ψ jest centrowane (odejmowana średnia po siatce); wyjście źródła przechodzi przez Softplus, więc jest nieujemne.
- **Architektura (kontrolna, S2):** U-Net/CNN o zbliżonej liczbie parametrów, tylko V0 i V3 przy N = 2 000. Sprawdza, czy wnioski nie dotyczą wyłącznie FNO. Parametry liczymy jako liczby rzeczywiste (waga zespolona liczy się podwójnie); FNO ma ich około 67,3 mln, prawie w całości w warstwach spektralnych, a U-Net musi się z tym zgadzać z dokładnością ±10%. lr strojone jest dla U-Net V0 na siatce z §7.1 (3 przebiegi, wd z `tuned.yaml`, N = 2 000, seed 100, kryterium `val_select`); U-Net V3 je dziedziczy, a wd i λ pochodzą z `tuned.yaml`.
- **Budżet:** stała liczba kroków optymalizatora dla wszystkich N (12 500 kroków, batch 16; dla N = 8 000 odpowiada to ok. 25 epokom). Mniejsze N oznaczają więcej epok.
- **Optymalizator:** AdamW + OneCycleLR z domyślnymi ustawieniami PyTorch (pct_start = 0.3, wygaszanie cosinusowe, div_factor = 25, final_div_factor = 10⁴) i max_lr = lr (strojone w §7.1); norma gradientu przycinana do 1.0.
- **Rozgrzewka członów fizycznych:** `warm(step) = clip((step − 1500) / 1500, 0, 1)`, co odpowiada 0 przez pierwsze 1 500 kroków (3 epoki przy bazowym N = 8 000, batch 16) i liniowemu wzrostowi do 1.0 w krokach 1 500–3 000 dla wszystkich N.
- **Seedy:** 5 seedów ewaluacyjnych (42-46). Seed steruje inicjalizacją i kolejnością danych. Ten sam seed daje tę samą inicjalizację we wszystkich wariantach (porównanie sparowane).
- **Kolejność danych:** każda epoka to nowa permutacja N próbek treningowych (generator z seedem przebiegu); niepełny ostatni batch epoki jest pomijany.
- **Wybór checkpointu:** wspólne kryterium dla wszystkich wariantów, `val_select = relL2(źródło) + 2·relL2(α)` na val (ID). Człony `L_ray` i `L_pos` nie wchodzą do kryterium. Ewaluacja co 500 kroków (25 ewaluacji na trening); zachowujemy najlepszy checkpoint.

### 7.1 Strojenie (równy budżet)
Strojenie na **val (ID)**, N = 2 000, **osobnym seedem 100** (poza seedami ewaluacji). Każdy wariant dostaje 9 konfiguracji:

| Wariant | Siatka |
|---|---|
| V0 | lr ∈ {3e-4, 1e-3, 3e-3} × wd ∈ {1e-4, 1e-3, 1e-2} |
| V1 | λ_pos ∈ {1, 15, 50} × wd ∈ {1e-4, 1e-3, 1e-2} |
| V2 | λ_ray ∈ {0.005, 0.02, 0.1} × wd ∈ {1e-4, 1e-3, 1e-2} |
| V3 | λ_ray ∈ {0.005, 0.02, 0.1} × λ_pos ∈ {1, 15, 50} |

V1–V3 biorą lr wybrane dla V0; V3 bierze z V0 także wd. Jeśli optimum leży na krawędzi siatki, siatki nie rozszerzamy; raportujemy to razem z wynikami.

Wybrana konfiguracja jest stała dla wszystkich N i seedów. Chodzi o to, żeby baseline nie był niedoregularyzowany względem wariantów z członami fizycznymi.

## 8. Metryki

Wszystkie liczone **per próbka** (nie jako średnie z batchy), na siatce 128×128, z elipsą pierścienia zgodną z `r_ell` soczewki.

**Główne (neutralne wobec wariantów):**

| ID | Definicja |
|---|---|
| M1 | `relL2(α)` w pasie `\|r_ell − θ_E\| < 0.5″` (elipsa o parametrach prawdziwej soczewki) |
| M2 | `relL2(źródło)` w aperturze R = 1.0″ wokół prawdziwego środka źródła (dla dużego n Sérsica centralny pik sięga do ~100× jasności w r_eff, więc M2 zdominowane jest przez centralne piksele) |

**Pomocnicze (neutralne):**

| ID | Definicja |
|---|---|
| M1b | jak M1, po odjęciu od błędu średniego wektora błędu ugięcia w pasie (mianownik bez zmian; usuwa degenerację z translacją źródła) |
| M1c | jak M1, po usunięciu z błędu ugięcia najlepiej dopasowanej transformacji mass-sheet i stałego przesunięcia w pasie: predykcja jest porównywana z `λ·α_true + (1−λ)·θ + c`, gdzie λ i c są dopasowane dla każdej próbki metodą najmniejszych kwadratów (mianownik bez zmian); raportujemy też dopasowane λ. Eksploracyjna diagnostyka tego, ile błędu leży wzdłuż kierunków, których obraz nie rozróżnia |
| M3 | `relL2(ψ)` po usunięciu stałej (gauge-fixed) |
| M4 | `relL2(α)` na całym polu (do porównania z M1) |
| M4b | błąd centroidu źródła [mas]: centroid predykcji ważony strumieniem względem centroidu prawdziwego obrazu źródła, oba w aperturze M2; błąd strumienia `F_pred/F_true − 1` w tej samej aperturze, raportowany jako mediana (obciążenie) i mediana wartości bezwzględnej (rozrzut) |

**Spójność fizyczna (osobna tabela, faworyzuje warianty, które to optymalizowały):**

| ID | Definicja |
|---|---|
| M5 | `χ²` nieobcięte liczone z `A_model` (PSF 0.10″ na każdej osi, także na A6), osobno na masce łuku (`clean_lensed > 3σ_prawdziwe`) i globalnie, z σ szacowaną z obserwacji (σ oracle tylko jako kontrola); pusta maska łuku daje NaN, agregacja przez nanmedian |
| M6 | udział pikseli ze ściśle `κ < 0` (κ = 0 się nie liczy) we wnętrzu siatki |

**Miara uogólnienia:** `R[v,a] = M1[v,a] / M1[v,ID]` (stosunek błędu na osi do błędu ID) oraz bezwzględne `M1[v,a]`. Raportujemy oba, bo sama luka `R` może maleć, gdy pogarsza się ID.

## 9. Eksperymenty

| ID | Opis | Rola |
|---|---|---|
| E-main | V0-V3 × N ∈ {500, 2 000, 8 000} × 5 seedów × wszystkie osie OOD | konfirmacyjny (H1, H2, H3) |
| S1 | V2 i V3 z obcięciem χ² (`chi2_mode = clamp`, max 100) zamiast pseudo-Hubera, N = 2 000, seedy 42–46, konfiguracje z `tuned.yaml` | czułość na sposób obcięcia χ² |
| S2 | U-Net/CNN (§7), V0 vs V3, N = 2 000, seedy 42–46 | czułość na architekturę |
| S3 | σ oracle zamiast σ szacowanej w `L_ray` (V2, V3), N = 2 000, seedy 42–46, konfiguracje z `tuned.yaml` | czułość na szum |
| S4 | obserwacje z `A_model` (wariant z *inverse crime*), V0 vs V3, N = 2 000; wszystkie podziały (train, val, test ID, OOD) generowane od nowa przez `A_model` na seedach z E-main, konfiguracje z `tuned.yaml` bez osobnego strojenia, seedy 42–46, dane w `data_s4/`, treningi z tagiem S4 | ile wyników zależy od zgodności operatorów |
| X1 | V4 (bez etykiet), N = 2 000; λ_ray i λ_pos z dostrojonego V3; checkpoint wybierany przez `val_select`, jak dla wszystkich wariantów (korzysta to z 1 000 oznaczonych próbek walidacyjnych i jest jawnie podane w raporcie) | eksploracyjny |
| X2 | rozszerzenie półnadzorowane: `L_ray` i `L_pos` na wszystkich 8 000 obserwacjach, `L_sup` na pierwszych N; V3, N = 2 000, seedy 42–46, konfiguracja z `tuned.yaml` | eksploracyjny (miesza więzy z dodatkowymi danymi) |
| X3 | jedno powtórzenie wybranych konfiguracji strojenia V0 i V3 (N = 2 000, seed 100) | skala szumu między przebiegami wynikającego z niedeterminizmu GPU; wyłącznie opisowo, nie zmienia wyboru ze strojenia |
| X4 | wariant R = `L_sup + λ_R·L_R`, `L_R = mean((∇²ψ)²)` we wnętrzu siatki (niefizyczna kara za krzywiznę ψ niezależnie od znaku); λ_R z 3 wartości strojonych przy N = 2 000, seed 100, potem 5 seedów (42–46); porównanie z V3 na osiach OOD jak w §10 | eksploracyjny; uruchamiany **tylko jeśli H1 jest poparta**; sprawdza, czy zysk V3 odzwierciedla ogólną regularyzację. Siatka ustalona z góry: λ_R takie, że λ_R·L_R na prawdziwym ψ zbioru treningowego równa się 1%, 10% i 100% końcowego treningowego `L_sup` wybranego przebiegu strojenia V0 |
| X5 | odniesienie parametryczne: dopasowanie metodą największej wiarygodności własnego modelu parametrycznego generatora (potencjał eliptyczny z shearem, źródło Sérsica; 14 parametrów) przez `A_model`, metodą gradientową z 8 losowymi startami z zakresów treningowych, z wyborem startu o najniższym χ² (σ̂ z obserwacji); próbki o seedach 200 000–200 049 z test ID i ich sparowane odpowiedniki na umiarkowanym poziomie A2, A3 i A4; metryki M1 i M2 jak w §8 | eksploracyjny punkt odniesienia, wyłącznie opisowo; uruchamiany po ewaluacji końcowej. Na test ID dopasowywana rodzina jest dokładnie poprawna, więc dopasowanie jest bliskie najlepszemu osiągalnemu; na A2–A4 model jest błędnie określony |

Liczba treningów w E-main: 4 × 3 × 5 = 60 (+ strojenie 36 + kontrole).

**Analiza S1–S4 i X1–X3** jest opisowa, bez testów hipotez: dla każdego przebiegu kontrolnego efekt `d` i `E1` względem jego odpowiednika z E-main (ten sam wariant, N i seed; dla S2 i S4 V3 względem V0 w tej samej architekturze lub na tych samych danych), ze średnią po seedach i 95% przedziałem t. Kontrole bez ponownego strojenia używają `tuned.yaml`, więc mierzą czułość przy ustalonych hiperparametrach.

**Kolejność przebiegów** (najpierw najważniejsze dla interpretacji): E-main, X3, S4, S2, S1, S3, X1, X2, X4 (tylko jeśli H1 jest poparta). Około 63 przebiegów kontrolnych (~75 h na GTX 1660) ponad E-main.

## 10. Statystyka i reguły decyzyjne

**Jednostki:**
- poziom **próbek testowych** (n = 500 na zbiór): zmienność danych testowych,
- poziom **seedów** (S = 5): zmienność treningu.

**Estymacja.** Dla wariantu `v`, seeda `s`, zbioru `a`: `m[v,s,a]` = mediana M1 po próbkach. Efekt względem V0 w skali logarytmicznej:

```
d[s,a] = log m[V3,s,a] − log m[V0,s,a]        (ujemne = V3 lepszy)
```

**Główny punkt końcowy E1** (jeden test, bez korekty):

```
E1[s] = średnia po osiach OOD a ∈ {A1..A6, poziom umiarkowany} z d[s,a]
```
Dla A4 przyjmuje się jedyny dostępny poziom; dla A6 poziom umiarkowany odpowiada L1 (PSF 0.12″).
Dla N = 2 000 (rozmiar odniesienia). H1 uznajemy za poparte, gdy jednocześnie:
1. średnia `E1[s]` po seedach `≤ log(0.95)` (poprawa co najmniej 5%),
2. 95% przedział ufności dla średniej (rozkład t, 4 stopnie swobody) nie zawiera 0,
3. `E1[s] < 0` w co najmniej 4 z 5 seedów.

**H2.** Nachylenie `E1` względem `log N`, dopasowane osobno w każdym seedzie (3 punkty na seed); średnie nachylenie po seedach z 95% przedziałem t (4 stopnie swobody). Dodatnie nachylenie oznacza, że korzyść z V3 rośnie, gdy N maleje. H2 uznajemy za popartą, gdy jednocześnie:
1. średnie nachylenie wynosi `≥ ln(1/0.95) / ln 16 ≈ 0.0185` (efekt przy N = 500 jest co najmniej o 5% silniejszy niż przy N = 8 000, ten sam próg praktyczny co w H1);
2. 95% przedział t nie zawiera 0;
3. nachylenie jest dodatnie w co najmniej 4 z 5 seedów.

**H3.** Różnica na ID `d[s,ID]` dla M1 i M2: nie-pogorszenie, gdy górna granica 95% CI `≤ log(1.05)`. Rozstrzygane przy N = 2 000.

**Osie osobno, składniki osobno (V1, V2 vs V0)** są analizami drugorzędnymi: korekta Holma na rodzinę (6 osi × 3 porównania = 18 testów), oznaczone jako takie w raporcie. Nie służą do potwierdzania H1.

**Dodatkowo (zawsze):** przedział bootstrapowy po próbkach dla `d` w każdym seedzie (95%), żeby było widać wkład zmienności zbioru testowego. Porównujemy przedział t po seedach z przedziałem bootstrapowym średniej po seedach; decyduje szerszy, w kryterium 2 dla H1 oraz dla H3 (H2 używa przedziału t). W każdej replikacji bootstrapu losujemy jeden zestaw indeksów próbek testowych, wspólny dla wszystkich seedów, obu wariantów i wszystkich zbiorów, bo zbiór testowy jest dla nich wspólny, a zbiory OOD są sparowane z test ID; przedział percentylowy, 10 000 replikacji. Testy drugorzędne to dwustronne testy t dla jednej próby po seedach (4 df) na efekcie osi, z poprawką Holma przy α = 0.05.

**Wynik zerowy jest wynikiem.** Jeśli H1 nie jest poparta, raport tak to stwierdza i pokazuje rozkłady `d`. Nie wolno zmieniać punktu końcowego, poziomu ani zbioru osi po obejrzeniu wyników.

## 11. Zagrożenia dla trafności

| Zagrożenie | Postępowanie |
|---|---|
| Więzy zgodne z generatorem (κ ≥ 0 zawsze prawdziwe w tej rodzinie) | Opisujemy w pracy. Wniosek dotyczy więzów poprawnych; nie bada szkód od więzów błędnych. Opcjonalnie oś ze składnikiem o κ < 0 (§15, pkt 4) |
| Inverse crime | `A_truth` ≠ `A_model` z konstrukcji, ale różnią się tylko rozdzielczością i próbkowaniem źródła (§5.1); S4 mierzy efekt |
| Dostrojenie baseline | Równy budżet strojenia (§7.1) |
| Wyciek OOD do strojenia | OOD dotykane tylko w finalnej ewaluacji; checkpoint po val (ID) |
| Wąska rodzina treningowa | Jawne w zakresie wniosków (§12) |
| Różne kryteria wyboru checkpointu | Wspólne `val_select` |
| Mało seedów | 5 seedów; przedziały t-Studenta pokazują niepewność; nie wyciągamy wniosków z różnic w obrębie rozrzutu seedów |
| Ukryte zależności: stała, mass-sheet | §3; M1b jako kontrola |
| Zbiór treningowy skończony vs strumień online | Celowe (§5.3); poza zakresem sprawdzenie strumienia online |
| Hiperparametry strojone tylko przy N = 2 000 | Podane jako ograniczenie H2: zależność efektu od N może częściowo odzwierciedlać gorsze dopasowanie λ, lr i wd przy N = 500 i 8 000 |
| Oznaczony zbiór walidacyjny większy niż najmniejszy zbiór treningowy | Wybór checkpointu używa 1 000 oznaczonych próbek dla każdego N; wnioski o małej ilości danych dotyczą tylko zbioru treningowego (§12) |
| Człony fizyczne jako ogólna regularyzacja | Sieć silnie się przeucza (pierwszy przebieg strojenia: treningowe `L_sup` 0.144 wobec `val_select` 0.506), więc zysk V3 może odzwierciedlać regularyzację w ogóle, a nie fizykę; plan tego nie rozdziela. Opisujemy to w dyskusji; V0 ma strojone weight decay (§7.1) |

## 12. Zakres wniosków

Wnioski dotyczą: danych syntetycznych z rodziny §5.2, sześciu osi z §6, architektur FNO i U-Net, pięciu seedów. **Nie dotyczą** danych rzeczywistych, innych rodzin soczewek ani innych funkcji straty. Trening bez etykiet (V4) jest eksploracją, a nie wynikiem. Soczewka jest potencjałem eliptycznym, a nie eliptycznym rozkładem masy: przy małym q izolinie gęstości przybierają kształt hantli, szczególnie na osi A1 q (do q ≈ 0.47); κ pozostaje dodatnie. Obrazy nie zawierają światła galaktyki soczewkującej. „Mało danych treningowych” dotyczy wyłącznie zbioru treningowego: wybór checkpointu zawsze korzysta z 1 000 oznaczonych próbek walidacyjnych.

## 13. Dziennik odstępstw (zmiany po zamrożeniu)

| Data | Co zmieniono | Powód | Wpływ na analizę |
|---|---|---|---|
| 2026-11-05 | Korekta seedów OOD z 300 000+ na 200 000-200 499 w §5.3 oraz uściślenie kierunków ekstrapolacji A1 w §6 | Usunięcie błędu logicznego w specyfikacji; parowanie wymaga identycznego seeda bazowego co test ID | Brak wpływu na hipotezy; warunek konieczny do fizycznego parowania próbek |
| 2026-11-08 | Uściślenie mapowania poziomu umiarkowanego dla A4 (stały) i A6 (L1: PSF 0.12″) w §6 i §10 | Usunięcie niejednoznaczności w definicji E1 dla osi o niestandardowej liczbie poziomów | Brak wpływu na hipotezy; uściślenie formalne przed uruchomieniem treningów |
| 2026-11-10 | Doprecyzowanie wzoru pseudo-Hubera w §2 oraz jawny wzór funkcji rozgrzewki w §7 | Usunięcie niejednoznaczności zapisu (Huber na pull ze skalowaniem 2c²; kroki rozgrzewki stałe względem N) | Zachowanie skali λ_ray zgodnej z clamp(max=100); deterministyczny harmonogram optymalizatora |
| 2026-11-11 | Przepisanie `SpectralConv2d` (wagi w układzie `[m1·m2, in, out]`; `modes`, `width`, `pad_ratio` bez zmian) | Mniej kopii pamięci i przyspieszenie przez `torch.bmm` | Brak; ta sama funkcja matematyczna, równoważność wyjścia i gradientów potwierdzona testem |
| 2026-11-11 | Korekta szacunku czasu w §15 pkt 1 | Profiler i smoke test wykazały ~0.32 s/krok (~72 min/trening zamiast <8 min; łącznie ~116 h na GTX 1660) | Brak; dotyczy planu obliczeń, nie hipotez, reguł decyzyjnych ani metryk |
| 2026-11-12 | Poprawa zapisu modułu w §8 (wiersz M1) | Dodanie ukośników przy pionowych kreskach (`\|r_ell − θ_E\|`), żeby nie rozbijało tabeli w Markdownie | Brak; poprawka formatowania |
| 2026-11-12 | Doprecyzowanie rozbicia czasu treningu i ewaluacji w §15 pkt 1 | Rozdzielenie czasu samego kroku treningowego (~0.32 s/krok) od czasu ewaluacji (25 × ~12 s), które łącznie dają ~72 min/trening | Brak; korekta precyzji opisu budżetu obliczeń |
| 2026-11-12 | Szczegóły generowania osi OOD w §6: znaczenie pasa A1, normalizacja A2, Plummer w A3 (b = szczytowe ugięcie, a = 0.1″, położenie środka), gaussy A4 i centroid ważony strumieniem, losowania pomocnicze przez `SeedSequence([seed, axis_id, level])` | Decyzje podjęte przed generowaniem danych, ale niezapisane; tekst zgodny z `generator.py` | Brak wpływu na hipotezy; opisuje zbiory w postaci, w jakiej je wygenerowano |
| 2026-11-12 | Definicje metryk w §8: M1b (odjęcie średniego wektora błędu w pasie, mianownik bez zmian), M5 (`A_model` z PSF 0.10″ na każdej osi, maska łuku `clean_lensed > 3σ_prawdziwe`, pusta maska = NaN + nanmedian), M6 (ściśle κ < 0) | Decyzje podjęte przy implementacji metryk, przed jakąkolwiek ewaluacją | Metryki ustalone przed obejrzeniem wyników |
| 2026-11-12 | Reguły decyzyjne w §10: H2 jako regresja per seed z przedziałem t (4 df); H3 rozstrzygane przy N = 2 000; „szerszy przedział” porównuje przedział t po seedach z bootstrapem średniej po seedach; Holm po 18 testach | Usunięcie niejednoznaczności reguł decyzyjnych | Reguły ustalone przed ewaluacją |
| 2026-11-12 | Procedura strojenia w §7.1: V1–V3 dziedziczą lr z V0, V3 także wd; siatki nie rozszerzamy, gdy optimum leży na krawędzi | Zgodność z `scripts/tune.py`; dziedziczenie uzgodnione przed strojeniem | Ustalone przed pierwszym przebiegiem strojenia |
| 2026-11-12 | Procedura S4 w §9: wszystkie podziały od nowa z `A_model` na seedach E-main, `tuned.yaml` bez osobnego strojenia, seedy 42–46, `data_s4/`, tag S4 | Pełna specyfikacja eksperymentu kontrolnego | Brak wpływu na E-main |
| 2026-11-12 | Specyfikacja osi Kneg w §15 pkt 4 (lustro A3 z b < 0, poza E1, `DIAG_LEVELS`; graniczny L1 zaakceptowany); aktualizacja uwagi o κ ≥ 0 w §2 | Doprecyzowanie opcjonalnej osi z §11 | Tylko diagnostyka, poza E1 |
| 2026-11-12 | Doprecyzowania opisowe w §5.1, §5.2, §7, §11 i §14: różnica operatorów, `extent` jako połowa szerokości, zakres kąta źródła, wejście i wyjście sieci, domyślne ustawienia OneCycleLR, przycinanie gradientu do 1.0, pomijany niepełny batch, ewaluacja co 500 kroków, zapis kroku i epoki referencyjnej, niedeterminizm GPU | Tekst nie opisywał tego, co robi kod | Brak; zmiany wyłącznie opisowe |
| 2026-11-12 | Ujednolicenie brzmienia §15 pkt 3 w wersji angielskiej z polską (średnia ilorazów logarytmicznych d) | Wersje językowe różniły się precyzją | Brak |
| 2026-11-12 | Dopisanie DOI zarchiwizowanego protokołu w Zenodo do §14 | Publiczny, niezmienialny znacznik czasu zamrożonego protokołu | Brak |
| 2026-11-12 | Zmiana nazwy modelu soczewki z „SIE” na izotermiczny potencjał eliptyczny w §5.2; konsekwencje dopisane do §12 | Tekst błędnie nazywał model zaimplementowany w `profiles.py`; kod i dane bez zmian | Brak wpływu na wyniki; ogranicza interpretację astrofizyczną, zwłaszcza osi A1 q |
| 2026-11-12 | Trzy zagrożenia dopisane do §11 (strojenie tylko przy N = 2 000, oznaczony zbiór walidacyjny, człony fizyczne jako ogólna regularyzacja); uwaga o M2 w §8 | Przegląd metodologiczny po pierwszym ukończonym przebiegu strojenia (V0, lr 3e-4, wd 1e-4) | Brak wpływu na reguły decyzyjne; ogranicza interpretację H1 i H2 |
| 2026-11-12 | Ujawnienie: seedy test ID 200 000–200 149 były używane bez żadnego modelu w `tests/test_data.py` i `scripts/check_chi2_truth.py` przy rozwijaniu estymatora σ̂ używanego w `L_ray`; testy dymne używały seeda 42 i zbioru walidacyjnego | Przejrzystość | Znikomy; żaden model nie był oceniany na zbiorach testowych przed ewaluacją końcową |
| 2026-11-12 | Ujawnienie: przebiegi strojenia zapisują stan gita z początku każdego przebiegu, a proces strojenia wykonuje kod wczytany przy swoim starcie (commit c4585d4); późniejsze przebiegi mogą więc pokazywać późniejszy commit lub flagę dirty | Pochodzenie wyników; kod treningu, straty i modelu nie zmienił się po c4585d4 | Brak |
| 2026-11-12 | Ustalona definicja M4b w §8 (centroid względem centroidu prawdziwego obrazu w aperturze; względny błąd strumienia ze znakiem, mediana i mediana wartości bezwzględnej) | Protokół nie określał centroidu odniesienia ani błędu strumienia; decyzja przed jakąkolwiek ewaluacją | Ustala metrykę pomocniczą przed wynikami |
| 2026-11-12 | Doprecyzowanie X1 (V4) w §9: λ z dostrojonego V3, checkpoint przez `val_select` | Zachowuje wspólne kryterium wyboru z §7; użycie oznaczonych danych walidacyjnych jest jawne | Wyłącznie eksploracyjne |
| 2026-11-12 | Dodanie X3 do §9: jedno powtórzenie wybranych konfiguracji strojenia V0 i V3 | Niedeterminizm GPU dał różnice ~0.01–0.015 w `val_select` między przebiegami strojenia w połowie treningu | Opisowe; wybór ze strojenia bez zmian |
| 2026-11-12 | Dodanie X4 do §9: warunkowa kontrola z niefizyczną karą wygładzającą, reguła siatki ustalona z góry | Odpowiada na zagrożenie „człony fizyczne jako ogólna regularyzacja” (§11); zarejestrowane przed jakimkolwiek wynikiem strojenia V1–V3 i przed wynikami testowymi | Eksploracyjne; uruchamiane tylko, jeśli H1 jest poparta |
| 2026-11-12 | Doprecyzowanie bootstrapu i reguł przedziałów w §10: indeksy wspólne dla seedów, wariantów i zbiorów (wcześniej „w obrębie każdego seeda”); przedział percentylowy, 10 000 replikacji; reguła szerszego przedziału dotyczy kryterium 2 dla H1 oraz H3; testy drugorzędne to testy t dla jednej próby z poprawką Holma przy α = 0.05 | Implementacja §10 w `src/evaluation/stats.py`; losowanie osobno w każdym seedzie traktowałoby jeden wspólny zbiór testowy jak pięć i zaniżało zmienność zbioru testowego | Ustala procedurę statystyczną przed jakimkolwiek wynikiem testowym; implementacja sprawdzona na danych syntetycznych o znanym efekcie |
| 2026-11-13 | H2 w §10 rozszerzona do trzech kryteriów na wzór H1: średnie nachylenie ≥ ln(1/0.95)/ln 16 ≈ 0.0185, przedział t bez 0, dodatnie nachylenie w ≥ 4 z 5 seedów; aktualizacja §15 pkt 2 | H2 nie miała progu praktycznego: test na danych syntetycznych pokazał, że nachylenie odpowiadające ~1% zmiany efektu w zakresie N = 500–8 000 mogło zostać uznane za poparte przy małym rozrzucie między seedami | Ostrzejsza reguła decyzyjna dla H2; ustalona przed jakimkolwiek wynikiem testowym i przed strojeniem V3 |
| 2026-11-13 | Doprecyzowanie S1, S2, S3 i X2 w §9 (N = 2 000, seedy 42–46, konfiguracje z `tuned.yaml`); S2 w §7: parametry liczone jako liczby rzeczywiste (FNO ≈ 67,3 mln, U-Net w granicach ±10%), lr strojone dla U-Net V0 na 3 wartościach i dziedziczone przez V3; dodana opisowa analiza kontroli i kolejność przebiegów | Protokół nie podawał seedów, N (S3), hiperparametrów ani sposobu analizy eksperymentów kontrolnych; liczba parametrów FNO z wagami zespolonymi była niejednoznaczna | Ustala eksperymenty kontrolne przed jakimkolwiek wynikiem testowym; bez zmian w H1–H3 |
| 2026-11-14 | Strojenie (§7.1) zakończone: 36 przebiegów, 43,4 h, wszystkie z commita 44991a6 przy czystym repozytorium. Wybrane (`configs/tuned.yaml`): V0 lr 3e-3, wd 1e-3; V1 λ_pos 50, wd 1e-4; V2 λ_ray 0.02, wd 1e-4; V3 λ_ray 0.02, λ_pos 15 (lr i wd z V0). Krawędzie siatek: lr na górnej krawędzi dla V0 (zysk 0,7% z 1e-3 do 3e-3 wobec 7% z 3e-4 do 1e-3), λ_pos na górnej krawędzi dla V1 (15 → 50 zmienia `val_select` o 0,002), wd na dolnej krawędzi dla V1 i V2; siatek nie rozszerzano. W każdym wierszu siatek wd zmienia `val_select` najwyżej o 0,0025, porównywalnie z szumem między przebiegami | Zapis wyniku strojenia wymagany przez §7.1 (krawędzie raportujemy, nie rozszerzamy) | Brak wpływu na reguły decyzyjne |
| 2026-11-14 | Obserwacja opisowa ze strojenia (zbiór walidacyjny, seed 100; nie jest testem żadnej hipotezy): najlepsze `val_select` V0 0,467, V1 0,450, V2 0,449, V3 0,446; końcowe treningowe `L_sup` V0 0,026, V1 0,052, V2 0,053, V3 0,067; `L_pos` na końcu V1 i V3 wynosi 0 na batchach treningowych | Baseline silnie się przeucza, a człony fizyczne podnoszą stratę treningową i obniżają walidacyjną, co wspiera zagrożenie „człony fizyczne jako ogólna regularyzacja” (§11) i znaczenie X4 | Brak wpływu na reguły decyzyjne; raportowane razem z tabelą strojenia |
| 2026-11-14 | Trainer po strojeniu: stan gita odczytywany raz na proces (kod faktycznie wykonywany), składowe walidacji `val_src` i `val_alpha` zapisywane obok `val_select`, `scripts/train.py` dostaje `--chi2_mode`, `--sigma_mode`, `--data_root` dla S1, S3 i S4 | Pochodzenie wyników i interpretacja; kryterium `val_select` liczone na próbkę dokładnie jak wcześniej (sprawdzone testem) | Brak; dotyczy E-main i późniejszych przebiegów |
| 2026-11-16 | Korekta §15 pkt 5 o zmierzone statystyki szumu zbioru walidacyjnego (szczytowy S/N na piksel, stosunek szumu fotonowego do tła, powierzchnia łuku) | Wcześniejszy opis reżimu szumu był jakościowy i podawał czynnik 2–3; zmierzony stosunek w szczycie obrazu to około 6,5, a dane leżą w reżimie wysokiego stosunku sygnału do szumu | Brak wpływu na dane, hipotezy i reguły decyzyjne; ogranicza interpretację osi A5 i realizmu symulacji (§12) |
| 2026-11-16 | Dodanie X5 do §9: parametryczne dopasowanie odniesienia na 50 próbkach test ID i ich odpowiednikach z A2, A3, A4, z ustalonym z góry zestawem próbek, liczbą startów i regułą wyboru. Pokaz na prawdziwej soczewce celowo nie jest włączony | Czytelnik zapyta, jak sieć wypada wobec klasycznego modelowania parametrycznego; zarejestrowane przed jakimkolwiek wynikiem testowym. Prawdziwe obrazy zawierają światło soczewki i mają znacznie niższy stosunek sygnału do szumu niż rodzina treningowa, więc porażka na nich nie dotyczyłaby pytania badawczego (§12) | Eksploracyjne; bez wpływu na H1–H3 |
| 2026-11-16 | Dodanie do §8 eksploracyjnej metryki M1c i dopasowanego współczynnika mass-sheet λ | Degeneracja mass-sheet była w §3 opisana jako nieusuwana; diagnostyka mierzy, czy ma znaczenie. Dodane przed jakąkolwiek ewaluacją testową; implementacja sprawdzona testem o znanym λ | Eksploracyjne; M1 i reguły decyzyjne bez zmian |
| 2026-11-16 | Ustalenie szczegółów implementacji X5 (`src/fitting/parametric.py`): Adam, 1 500 kroków, krok 0,02 w jednostkach zakresu treningowego z wygaszaniem kosinusowym do zera; zwykłe χ² (średni kwadrat reszt znormalizowanych, bez przycinania); parametry rzutowane po każdym kroku na szerokie granice fizyczne (θ_E 0,3–2,5″, q_lens 0,3–1, środek soczewki ±0,5″, shear ±0,3, amplituda 0,01–10, r_eff 0,03–1,5″, n 0,3–6, środek źródła ±1,5″, q_src 0,2–1, kąty bez ograniczeń); starty losowane generatorem o seedzie 7 000 000 + seed danych, więc sparowane próbki mają te same starty; zbiory: test ID, A2 poziom 2, A3 poziom 2, A4 (jeden poziom); zapisywane są wszystkie metryki z §8, raportowane M1 i M2. Przepis sprawdzono na 10 próbkach walidacyjnych (seedy 100 000–100 009): mediana M1 0,0027, mediana M2 0,059, mediana najlepszego χ² 1,04, mediana 2 z 8 startów w granicach 5% najlepszego χ² | §9 ustalał zestaw próbek, liczbę startów i regułę wyboru, ale nie optymalizator; ustalono go tutaj wyłącznie na danych walidacyjnych, przed jakimkolwiek wynikiem testowym. Odsetek startów osiągających najlepsze χ² jest raportowany, bo dopasowanie jest wielomodalne | Eksploracyjne; bez wpływu na H1–H3 |
| 2026-11-16 | Ujednolicenie wersji językowych w §15: z polskiego pkt 2 usunięto zdanie, nieobecne w wersji angielskiej, że różnica 5% w błędzie kąta ugięcia odpowiada przesunięciom kaustyk o kilka milisekund łuku i leży powyżej szumu dyskretyzacji; z angielskiego pkt 1 usunięto stwierdzenie, że pięć seedów zapewnia moc statystyczną | Obie wersje muszą mówić to samo; żadne z usuniętych stwierdzeń nie było zweryfikowane | Redakcyjne; progi, hipotezy i reguły decyzyjne bez zmian. Przy tej okazji uzasadnienia obecne tylko w polskich pkt 3 i 4 dodano do wersji angielskiej, a pkt 1 i 2 zapisano w obu wersjach tą samą notacją |
| 2026-11-16 | Zmierzona różnica między `A_truth` i `A_model` (§5.1), z czystych obrazów zbioru walidacyjnego wyrenderowanych oboma operatorami dla identycznych ψ, źródła i losowania szumu (`data/val` i `data_s4/val`): względna różnica L2 czystego obrazu, mediana 2,9% (90. percentyl 8,4%, maksimum 24%); prawdziwe (ψ, źródło) przepuszczone przez `A_model` mają χ² powyżej oczekiwanego dla szumu o medianę 0,04 na całej siatce i 0,15 na masce łuku (90. percentyl 0,24 i 0,92) | §5.1 nazywał różnicę małą bez podania liczby | Brak wpływu na dane, hipotezy i reguły decyzyjne; prawda nie jest dokładnym minimum `L_ray`, a idealna rekonstrukcja ma χ² na łuku około 1,15 zamiast 1 (istotne dla M5 i S4) |
| 2026-11-16 | Ujawnienie wersji PyTorcha: główne zbiory (`data/train`, `val`, `test_id`, `ood`) wygenerowano w PyTorchu 2.15.0 (wersja CPU); wszystkie treningi, zbiory Kneg i `data_s4/` używają PyTorcha 2.6.0+cu124, czyli wersji z `requirements.txt`. Ponowne wygenerowanie pierwszych 50 próbek walidacyjnych w 2.6.0+cu124 odtwarza każdą zapisaną tablicę co do bitu (`scripts/check_dataset_regeneration.py`) | Przejrzystość; wersje są zapisane w `meta.json` każdego zbioru | Brak: dane są identyczne w obu wersjach |
| 2026-11-16 | Ujawnienie: przy sprawdzaniu zbiorów tę samą statystykę różnicy operatorów oraz równość ψ, źródła, parametrów i losowań szumu między `data/` i `data_s4/` policzono także na `test_id`, `ood/A3_L2` i `ood/A6_L2` (mediana względnej różnicy czystego obrazu 3,2%, 3,2% i 2,3%), a parowanie Kneg–A3 sprawdzono na pierwszych 50 próbkach `test_id`, `ood/A3_L2` i `diag/Kneg_L2`. Czytano wyłącznie zapisane tablice danych; nie użyto żadnego modelu | Przejrzystość | Pomijalny; żadnego modelu nie oceniano na zbiorze testowym, a liczby wpisane do tego dziennika pochodzą ze zbioru walidacyjnego |
| 2026-11-17 | Zakończenie E-main (60 przebiegów, 14–17 listopada, commit `3e2e10d`). Dla każdego przebiegu przed jakąkolwiek ewaluacją testową sprawdzono: obecność wag, historii i metadanych; czyste drzewo robocze; hiperparametry równe `configs/tuned.yaml`; 12 500 kroków z 25 ewaluacjami i bez NaN; ten sam `configs/prior.yaml`; zapisany checkpoint jest minimum `val_select`. Próba kodu ewaluacji (commit `903edd3`) wyłącznie na zbiorze walidacyjnym: wszystkie metryki z §8 dla 60 przebiegów × 1 000 próbek bez wartości NaN i nieskończonych, a średnia M4 odtwarza `val_alpha` zapisane w trakcie treningu z względną dokładnością 2·10⁻⁷ dla każdego przebiegu. Protokół i kod zarchiwizowane w Zenodo jako wersja `protocol-v1.2` ([10.5281/zenodo.24312573](https://doi.org/10.5281/zenodo.24312573)) z commitu `903edd3`, przed ewaluacją końcową. Ten wpis został zacommitowany po tym wydaniu; zarchiwizowany §13 kończy się na 2026-11-16, a kod (`src/`, `scripts/`, `configs/`) nie zmienił się od `903edd3` | Utrwala stan eksperymentu i kodu ewaluacji przed otwarciem zbiorów testowych | Brak; zbiory testowe, OOD i diagnostyczne nietknięte |
| 2026-11-17 | Ewaluacja końcowa uruchomiona jeden raz, 15:02–17:26 CET, z commitu `9473f75` (czysty; kod identyczny z `903edd3`, wydanie `protocol-v1.2`), a po niej `scripts/make_tables.py`: 60 przebiegów × 29 zbiorów (test ID, 24 OOD, 3 Kneg, walidacja). Decyzje według §10: **H1 potwierdzona** (N = 2 000: E1 = −0,100, czyli M1 niższe o 9,5%; rozstrzygający przedział bootstrapowy [−0,113, −0,089], przedział t [−0,108, −0,092]; E1 < 0 w 5 z 5 seedów); **H2 potwierdzona** (średnie nachylenie 0,0245 na jednostkę ln N, przedział t [0,014, 0,035], dodatnie w 5 z 5 seedów); **H3 potwierdzona** (górne granice −0,083 dla M1 i −0,031 dla M2, obie ≤ ln 1,05). Ponieważ H1 jest potwierdzona, X4 zostanie wykonane zgodnie z §9 | Zapis jedynego otwarcia zbiorów testowych i wyniku zarejestrowanych z góry reguł decyzyjnych | Decyzje podjęte mechanicznie przez zamrożony kod; żadna reguła, punkt końcowy, poziom ani zestaw osi nie zostały zmienione |
| 2026-11-18 | Kod kontroli S2 dodany po E-main i ewaluacji końcowej: `TrainConfig.arch` (domyślnie `"fno"`, `"unet"` dla S2) i `build_model`, który tworzy FNO dokładnie tak jak wcześniej, więc przebiegi z wartością domyślną się nie zmieniają; `runner.load_model` odczytuje architekturę z `meta.json` przebiegu (FNO, gdy jej brak); konfiguracje zapisane przed dodaniem tego pola są porównywane tak, jakby miało ono wartość domyślną; `scripts/run_s2.py` stroi lr dla U-Net V0 na {3·10⁻⁴, 10⁻³, 3·10⁻³} (wd z `tuned.yaml`, N = 2 000, seed 100), a następnie trenuje V0 i V3 z seedami 42–46, zgodnie z §7 i §9. Przebiegi U-Neta włączają automatyczny dobór algorytmów cuDNN (`torch.backends.cudnn.benchmark`), zmierzone 0,79 zamiast 1,35 s na krok treningu na GTX 1660; przebiegi FNO mają go wyłączonego, jak w E-main, a każdy przebieg zapisuje to ustawienie w `meta.json` | S2 wymaga drugiej architektury; E-main, X3 i S4 wykonano przed tą zmianą | Brak wpływu na wykonane przebiegi i decyzje; przebiegi S2 zapisują commit, z którego je trenowano |
| 2026-11-18 | Kod i szczegóły S1, S3, X1, X2 i X4 ustalone przed jakimkolwiek przebiegiem tych kontroli (`scripts/run_s1.py`, `run_s3.py`, `run_x1.py`, `run_x2.py`, `run_x4.py`): S1 i S3 używają istniejących opcji `chi2_mode = clamp` i `sigma_mode = oracle`. X1: V4 nie ma rozgrzewki, bo nie ma członu nadzorowanego, od którego mógłby zacząć; lr, wd i λ ze strojonego V3; seedy 42–46. X2: w każdym kroku losowana jest oznaczona paczka 16 próbek z pierwszych 2 000 dla `L_sup` i druga paczka 16 z wszystkich 8 000 obserwacji dla `L_ray` i `L_pos` (osobny strumień danych, seed + 100 003), gradienty sumowane, ta sama rozgrzewka co w V3. X4: `L_R` używa tego samego laplasjanu co `L_pos` (wnętrze siatki) i tej samej rozgrzewki co człony fizyczne; lr i wd ze strojonego V0; reguła siatki z §9 daje, przy końcowym treningowym `L_sup` wybranego przebiegu strojenia V0 przyjętym jako ostatnia zapisana wartość (0,02561, średnia z kroków 12 001–12 500) i `L_R` prawdziwego ψ uśrednionym po pierwszych 2 000 próbkach treningowych (1,2727), λ_R ∈ {2,01·10⁻⁴, 2,01·10⁻³, 2,01·10⁻²}. Warianty bez odpowiednika w E-main (V4, R) są raportowane względem V0 i V3 z E-main o tym samym seedzie | §9 nie ustalał tych szczegółów; ustalono je przed jakimkolwiek przebiegiem tych kontroli | Kontrole eksploracyjne lub opisowe; bez wpływu na H1–H3. Wartości domyślne pozostawiają V0–V3 bez zmian |
| 2026-11-21 | S2 zakończone: lr dla U-Neta V0 wybrane 10⁻³ (wewnątrz siatki; `val_select` 0,2865, 0,2618, 0,2880 dla 3·10⁻⁴, 10⁻³, 3·10⁻³; `results/tuning_s2.json`), potem V0 i V3 z seedami 42–46, wszystkie 13 przebiegów z czystego repozytorium, z autotuningiem cuDNN. Część przebiegów zwolniła 4–12× na krok treningu po kilku przebiegach U-Neta w jednym procesie Pythona (seed 43: 10,6 h i 12,5 h, V0 seed 44: 5,6 h, wobec ok. 2,0–2,7 h w pozostałych), najpewniej dlatego, że pamięć GPU trzymana przez PyTorcha narastała między przebiegami i U-Net (ok. 4,6 GiB w szczycie) przestał mieścić się w 6 GiB karty GTX 1660, więc sterownik przeniósł jej część do współdzielonej pamięci systemowej; dotychczasowe 108 przebiegów FNO (strojenie, E-main, S4 i X3; ok. 2,9 GiB) nigdy nie doszły do tej granicy i trwały po 1,2–1,3 h. Pierwsza próba `S2_V3_N2000_s44` została zatrzymana po ok. 8 h (ostatni zapisany krok 4 500), komputer zrestartowany, a `scripts/run_s2.py` uruchomiony ponownie (gotowe przebiegi są pomijane); pierwsza próba `S2_V3_N2000_s45` została zatrzymana po ok. 1 h (ostatni zapisany krok 1 500). `S2_V3_N2000_s45`, `S2_V0_N2000_s46` i `S2_V3_N2000_s46` trenowano następnie każdy w osobnym procesie przez `scripts/train.py`, z konfiguracją zapisaną przez `run_s2.py` (sprawdzoną pole po polu z konfiguracjami zapisanymi w gotowych przebiegach S2). Zatrzymane przebiegi zaczynano od kroku 0. Przebiegi strojenia, seedy 42–43 i `S2_V0_N2000_s44` mają zapisany commit `fba1a99`, pozostałe pięć `ed00fcd`; między tymi commitami dodano tylko opcje dla S1, S3, X1, X2 i X4 (`lensing_loss.py`, `trainer.py`, `controls.py`), nieaktywne dla V0 i V3 przy ustawieniach domyślnych. Z autotuningiem cuDNN powtórzony przebieg nie jest bitowo identyczny z zatrzymanym (`val_select` po 500 krokach: 1,008 wobec 1,089 dla seeda 44, 0,990 wobec 1,056 dla seeda 45) | Spowolnienie stacji roboczej | Brak wpływu na konfiguracje i reguły decyzyjne; przebiegi S2 różnią się tylko czasem trwania i zapisanym commitem |
| 2026-11-25 | Kontrole zakończone. S1, S3, X1, X2 i X4 trenowane od 2026-11-21 do 2026-11-24 z commita `fb396c4` (czyste repozytorium), każdy skrypt kontroli w osobnym procesie; ewaluacja `--final` z `527be0c` (czyste; różni się od `fb396c4` tylko plikiem `README.md`). X5 wykonane na test ID, A2 L2, A3 L2 i A4 L1 (po 50 próbek) z `527be0c`. X2 trwało 7,9–8,4 h na przebieg zamiast ok. 2,5 h, najpewniej dlatego, że pamięć GPU znów przeszła do współdzielonej pamięci systemowej (ewaluacje na walidacji też zwolniły, ok. pięciokrotnie); wpływa to tylko na czas trwania. X4: λ_R wybrane na górnym brzegu siatki (100% `L_sup`; `val_select` 0,4681, 0,4686, 0,4663 dla 1%, 10%, 100%); jak w §7.1, siatki nie poszerzano. Wyniki: `results/tables/controls.md`, `results/x5/summary.md` | Zakończenie §9 | Brak wpływu na reguły decyzyjne; kontrole są opisowe |
| 2026-11-25 | Dwa zdania zamrożonego tekstu nie odpowiadają temu, co faktycznie powstało. §10 „przedział bootstrapowy po próbkach dla `d` w każdym seedzie”: przedziałów bootstrapowych dla poszczególnych seedów nigdy nie liczono; wpis z 2026-11-12 zastąpił je jednym przedziałem bootstrapowym średniej po seedach, z indeksami wspólnymi dla seedów, i tylko ten przedział jest raportowany. Wpis z 2026-11-21 podawał najpierw 72 przebiegi FNO, pomijając 36 przebiegów strojenia; poprawiono na 108 (wszystkie trwały 1,2–1,3 h). §14 „`scripts/make_tables.py` odtwarza każdą tabelę i rysunek”: odtwarza tabele i rysunki E-main z zapisanych metryk na próbkę (zapisywanych z checkpointów przez `scripts/evaluate_all.py`); tabele kontroli tworzy `scripts/make_controls.py`, tabelę X5 `scripts/run_x5.py`, a rysunki w `README.md` są kopiami w `docs/figures/` | Wykryte przy końcowym sprawdzeniu protokołu z kodem i wynikami | Brak; doprecyzowanie tego, co jest raportowane |
| 2026-11-30 | Korekta wpisu z 2026-11-14, który podaje, że wszystkie 36 przebiegów strojenia pochodzi z commita 44991a6 przy czystym repozytorium. Przebiegi strojenia zapisują commit `c4585d4` (1 przebieg), `0250780` z flagą dirty (1), `9de209e` (1), `44991a6` (23) i `f3eaf37` (10), bo wtedy stan gita odczytywano na początku każdego przebiegu. 36 przebiegów szło jeden po drugim bez przerw w jednym procesie, więc wszystkie wykonywały kod wczytany na jego początku (`c4585d4`), zgodnie z ujawnieniem z 2026-11-12. Między `c4585d4` a `f3eaf37` zmienił się tylko kod ewaluacji i generator osi Kneg; kod treningu, straty i modelu nie | Wykryte przy porównaniu metadanych przebiegów z §13 | Brak wpływu na wyniki i decyzje; poprawia zapis pochodzenia |

## 14. Reprodukowalność

- Wszystkie parametry w `configs/*.yaml`. Raport zawiera hash konfiguracji i commita.
- Zbiory zapisane na dysku z sumą kontrolną. Testy: rozłączność, odtwarzalność, zgodność siatek `A_truth` / `A_model`.
- `scripts/make_tables.py` odtwarza każdą tabelę i rysunek z zapisanych checkpointów, bez ręcznych kroków.
- Dla każdego checkpointu zapisujemy: wariant, N, seed, konfigurację, `val_select`, krok i epokę referencyjną (krok / 500, czyli epoki przy N = 8 000).
- Zbiory danych i inicjalizacja są bitowo powtarzalne; trening na GPU nie jest (niedeterministyczne jądra FFT i backward `grid_sample`), więc powtórzone treningi z tym samym seedem mogą się minimalnie różnić.
- Wagi warstwy `SpectralConv2d` są spłaszczone do kształtu `(modes1 * modes2, in_channels, out_channels)` pod akcelerację obliczeń przez `torch.bmm` zamiast operacji `einsum` (równoważne numerycznie, inny format kluczy w `state_dict`).
- Zamrożony protokół, z dziennikiem §13 i kodem, jest zarchiwizowany w Zenodo przed jakąkolwiek ewaluacją na zbiorach testowych: wersja `protocol-v1.0` (dziennik do 2026-11-12), [10.5281/zenodo.24164619](https://doi.org/10.5281/zenodo.24164619), oraz wersja `protocol-v1.2` (commit `903edd3`, dziennik do 2026-11-16; kod użyty w ewaluacji końcowej), [10.5281/zenodo.24312573](https://doi.org/10.5281/zenodo.24312573). Wszystkie wersje: [10.5281/zenodo.24164618](https://doi.org/10.5281/zenodo.24164618).

## 15. Rozstrzygnięcia decyzji (stan zamrożony)

1. **Liczba seedów i wykonalność obliczeniowa:** Utrzymujemy 5 seedów (42–46) i pełną macierz 60 treningów w E-main. Pojedynczy trening FNO przy 12 500 krokach na karcie GTX 1660 zajmuje około 72 minut (12 500 kroków po ~0.32 s plus 25 ewaluacji po ~12 s), co daje łącznie około 72 godzin obliczeń dla E-main (~116 godzin z fazą 36 przebiegów strojenia). Pierwotnie szacowano 7–8 godzin łącznie. 5 seedów zapewnia 4 stopnie swobody w teście t-Studenta ($t_{0.05} = 2.776$), chroniąc analizę przed nadmiernie szerokimi przedziałami ufności typowymi dla 3 seedów.
2. **Progi istotności:** Próg poprawy 5% (`ln ≤ -0.051`) oraz próg nie-pogorszenia 5% (`ln ≤ +0.049`) z §10 są zamrożone. Ten sam próg 5%, wyrażony jako nachylenie `E1` na jednostkę `ln N` (`≥ 0.0185`), dotyczy H2 (dodane 2026-11-13, zob. §13).
3. **Agregacja osi A1:** Oś A1 wchodzi do głównego punktu końcowego E1 jako pojedyncza oś, liczona jako średnia arytmetyczna z logarytmicznych ilorazów dla jej czterech podosi: $\theta_E$, $q$, $\gamma$ oraz położenia źródła. Zapobiega to sytuacji, w której ekstrapolacja granic generatora dominuje nad strukturalnymi osiami OOD (substruktury, profil, operator).
4. **Oś z masą ujemną $\kappa < 0$:** Dodajemy oś kontrolną z profilem o lokalnie ujemnej gęstości masy, lecz traktujemy ją wyłącznie jako osobną analizę czułości poza głównym punktem końcowym E1. Pozwala to jawnie wykazać w dyskusji ewentualny bias wprowadzany przez człon $L_{\mathrm{pos}}$ przy złamaniu założeń generatora, bez zniekształcania konfirmacyjnego testu hipotezy H1. Realizacja: dokładne lustro A3 (ten sam strumień losowań, a = 0.1″, odwrócony znak b), poza E1 i poza `N_LEVELS` (osobne `DIAG_LEVELS`). Na poziomie L1 mniej więcej połowa próbek łamie κ ≥ 0; ten graniczny poziom jest zaakceptowany.
5. **Wzmocnienie detektora:** Pozostawiamy parametr `gain = 500.0`. Przy tym wzmocnieniu człon fotonowy zrównuje się z członem tła przy strumieniu `500·σ₀²` (0,2 dla σ₀ = 0,02), znacznie poniżej typowych strumieni łuków, więc szum na łukach jest zdominowany przez człon fotonowy. Pomiar na zbiorze walidacyjnym (2026-11-16): mediana szczytowego strumienia obrazu 8,5, przy którym szum fotonowy przewyższa szum tła około 6,5 raza (σ₀ = 0,02); mediana szczytowego stosunku sygnału do szumu na piksel 64 (percentyle 5–95: 42–93); obszar powyżej 3σ zajmuje medianowo 24% pola. Dane reprezentują więc reżim wysokiego stosunku sygnału do szumu.
