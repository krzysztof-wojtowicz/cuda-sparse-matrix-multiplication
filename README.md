# Mnożenie macierzy rzadkich (CUDA)

Mnożenie macierzy rzadkiej przez wektor (**SpMV**) i macierzy rzadkiej przez
macierz (**SpGEMM**) dla formatów **COO**, **CSR** i **CSC**. Każda operacja ma
wersję sekwencyjną na CPU, własne kernele GPU oraz wersję referencyjną
z biblioteki **cuSPARSE**. Dwa tryby pracy:

- **tryb plikowy** – wczytuje A oraz x (lub B) z plików tekstowych, mnoży,
  sprawdza wynik i zapisuje go do pliku;
- **tryb generowany** – testuje wydajność na macierzach losowych (zadana gęstość)
  i pasmowych (zadana szerokość pasma) i wypisuje tabele poprawności / czasów.

## Kompilacja

Wymagania: CUDA Toolkit 12.x (z cuSPARSE), CMake ≥ 3.22 i kompilator C++17.
Żadne inne biblioteki nie są potrzebne.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

Kod jest kompilowany dla compute capability 6.1 (GTX 1060) i 7.5 (Tesla T4),
a dodatkowo jako PTX, który działa także na nowszych GPU. CUDA 13+ nie obsługuje
już 6.1, więc wtedy budowana jest tylko wersja 7.5. Architekturę można wybrać
samodzielnie, np. `-DCMAKE_CUDA_ARCHITECTURES=75`; po jej zmianie należy najpierw
usunąć katalog `build/`.

Wynikiem kompilacji jest program `build/sparse_mm`.

## Przykłady z katalogu `data/`

```bash
./run_examples.sh [katalog-build] [dodatkowe opcje sparse_mm]
```

Skrypt liczy wszystkie iloczyny plików przykładowych i zapisuje wyniki do `results/`:

| Iloczyn | Plik wynikowy |
|---|---|
| MC2 × MR2 (gęsta 1024 × 1024, wszystkie 3.75) | `results/MC2xMR2.csv` |
| MR2 × MC2 (jeden element (2, 2) = 3840) | `results/MR2xMC2.csv` |
| RND1 × RND2, RND2 × RND1 | `results/RND1xRND2.csv`, `results/RND2xRND1.csv` |
| MC2 · VEC1024, MR2 · VEC1024 | `results/MC2xVEC1024.csv`, `results/MR2xVEC1024.csv` |
| RND1 · VEC999, RND2 · VEC1023 | `results/RND1xVEC999.csv`, `results/RND2xVEC1023.csv` |

Skrypt kończy się komunikatem `All runs OK`; jego kod wyjścia to liczba
nieudanych uruchomień.

## Użycie

```
./build/sparse_mm <spmv|spgemm> [opcje]
```

### Tryb plikowy (podano `--a`)

| Opcja | Znaczenie |
|---|---|
| `--a PLIK` | macierz A |
| `--b PLIK` | `spgemm`: macierz B (wymagana) |
| `--x PLIK` | `spmv`: wektor x (domyślnie losowy, z `--seed`) |
| `--out PLIK` | zapisz wynik do PLIKU |

```bash
./build/sparse_mm spgemm --a data/RND1.csv --b data/RND2.csv --out results/RND1xRND2.csv
./build/sparse_mm spmv   --a data/RND1.csv --x data/VEC999.csv --out results/RND1xVEC999.csv
```

Każda implementacja liczy iloczyn, który jest porównywany z wynikiem CPU. Plik
wynikowy jest zapisywany tylko wtedy, gdy wszystkie porównania zakończyły się
sukcesem; zawiera wynik naszych kerneli GPU (SpGEMM: COO, SpMV: CSR vector).

### Tryb generowany

Opcje typu `LISTA` przyjmują wartości rozdzielone przecinkami; uruchamiana jest
każda kombinacja.

| Opcja | Znaczenie | Domyślnie |
|---|---|---|
| `--matrix random\|banded` | struktura macierzy | `random` |
| `--n LISTA` | rozmiar n × n | `10000` |
| `--rows LISTA`, `--cols LISTA` | tylko random: rozmiary niekwadratowe | `--n` |
| `--density LISTA` | random: prawdopodobieństwo, że element jest niezerowy | `1e-3` |
| `--band LISTA` | banded: połowa szerokości pasma k (a_ij ≠ 0 tylko gdy \|i−j\| ≤ k) | `8` |
| `--fill LISTA` | banded: prawdopodobieństwo, że pozycja w paśmie jest niezerowa | `1` |

Generowane wartości należą do [0.1, 2.5). Dla SpGEMM macierz B jest generowana tak
samo jak A (seed + 1). Konfiguracja, która nie mieści się w pamięci, jest
oznaczana jako `SKIPPED`.

```bash
./build/sparse_mm spmv --n 100000 --density 1e-5,1e-4,1e-3          # różne gęstości
./build/sparse_mm spmv --matrix banded --n 1000000 --band 0,1,4,16  # różne szerokości pasma
./build/sparse_mm spgemm --n 10000 --density 1e-4,1e-3 --cpu-reps 1
./build/sparse_mm spgemm --n 50000 --density 1e-3 --no-cpu          # bez wolnego CPU
```

### Opcje wspólne

| Opcja | Znaczenie | Domyślnie |
|---|---|---|
| `--reps N` | liczba mierzonych uruchomień GPU (po jednym rozgrzewającym) | `20` |
| `--cpu-reps N` | liczba mierzonych uruchomień CPU | `3` |
| `--no-cpu` | pomiń CPU; referencją staje się cuSPARSE | – |
| `--seed N` | ziarno losowania (A: N, x / B: N + 1) | `42` |
| `--help` | wypisz instrukcję użycia | – |

Kod wyjścia: 0 – wszystkie porównania poprawne, 1 – błędny wynik lub błąd
wykonania, 2 – niepoprawne opcje. Przy błędzie CUDA / cuSPARSE program wypisuje
wywołanie, które się nie powiodło, i zwalnia całą pamięć GPU.

## Formaty plików

Pliki tekstowe.

**Macierz (COO)** – nagłówek, a następnie jedna linia na każdy niezerowy element,
indeksy od 0, posortowane według (wiersz, kolumna):

```
rows, cols, nnz
row, col, value
...
```

**Wektor** – liczba elementów, a następnie jedna wartość na linię (zera też
są zapisywane):

```
3
0.5000
0.0000
-1.2500
```

Pliki wejściowe są walidowane (nagłówek, liczba wpisów, zakres indeksów,
kolejność, brak duplikatów); komunikat błędu podaje nazwę pliku i numer linii.
Akceptowane są końce linii LF i CRLF. Wartości wyjściowe mają 4 miejsca po
przecinku. Element wyniku SpGEMM, którego iloczyny zsumowały się do 0, jest
zachowywany i zapisywany jako `0.0000`.

## Tabele wyników

Jeden wiersz na implementację, pogrupowane według formatu:

| Kolumna | Znaczenie |
|---|---|
| `H2D ms`, `D2H ms` | kopiowanie na GPU / z GPU |
| `setup ms` | cuSPARSE SpMV: deskryptory + bufor roboczy |
| `compute ms` | średnia ± odchylenie standardowe z powtórzeń |
| `e2e ms` | całość: H2D + setup + compute + D2H (wiersze CPU: compute) |
| `speedup` | czas CPU / czas compute (ten sam format) |
| `speedup e2e` | czas CPU / czas e2e (ten sam format) |
| `rel err`, `check` | błąd względem referencji, `OK` jeśli ≤ 1e-4 |

Dla SpGEMM linie pod tabelą rozbijają czas GPU na poszczególne etapy.

Błąd każdego elementu to `|a − b| / max(|a|, |b|, 0.01 · max|ref|)`: elementy
znacznie mniejsze od największego są porównywane bezwzględnie, ponieważ sumy
wartości o różnych znakach, która zredukowała się do ~0, nie da się sensownie
porównać względnie. Dla SpGEMM struktura (położenie niezerowych elementów) musi
się dodatkowo zgadzać dokładnie.

## Struktura projektu

```
include/, src/
  formats.h            COO / CSR / CSC na hoście (osobne tablice indeksów i wartości)
  device_formats.cuh   odpowiedniki na GPU (RAII DeviceBuffer<T>)
  conversions          coo2csr, coo2csc, walidacja formatów
  generators           macierze losowe i pasmowe
  cpu_reference        sekwencyjne SpMV i SpGEMM
  spmv_kernels         SpMV na GPU: CSR scalar, CSR vector, COO, CSC
  scan                 exclusive scan na GPU, używany przez SpGEMM
  spgemm_kernels       SpGEMM na GPU (tablica haszująca na wiersz); CSC przez C^T = B^T A^T, COO przez CSR
  cusparse_wrappers    cuSPARSE na naszych macierzach w pamięci GPU
  benchmark            przebieg dla jednej konfiguracji, porównania, tabele
  file_io              pliki tekstowe z macierzami / wektorami
  cuda_utils.cuh       sprawdzanie błędów, timery, DeviceBuffer, informacje o GPU
  main.cu              obsługa linii poleceń
data/                  przykładowe macierze i wektory
results/               wyniki run_examples.sh
run_examples.sh        wszystkie iloczyny z data/ -> results/
```

---

**Autor:** Krzysztof Wójtowicz<br>
**Przedmiot:** Procesory graficzne w zastosowaniach obliczeniowych @ MiNI PW
