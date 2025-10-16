/*
  DBSCAN (detección de ruido) — SERIAL con argumentos
  ---------------------------------------------------
  Uso:
    dbscan_serial.exe <X> <epsilon> <min_samples>
    Ejemplos:
      dbscan_serial.exe 4000 0.03 10     -> lee ./4000_data.csv y escribe ./4000_results.csv

  Entrada:
    - CSV sin encabezado, 2 columnas float separadas por coma:  x,y

  Salida:
    - CSV sin encabezado, 3 columnas: x,y,label  con label ∈ {0,1}
      1 = NO ruido (core 1er orden o "rescatado")
      0 = ruido

  Reglas:
    - Distancia Euclidiana con umbral inclusivo: d(p_i, p_j) <= epsilon
    - NO contamos auto-distancias (i != j)
    - Core de 1er orden: vecinos(i) >= min_samples
    - Rescate: si label(i)==0 y existe core j con d(i,j)<=epsilon → label(i)=1

  Notas:
    - Se usa omp_get_wtime() sólo como temporizador (no hay paralelismo aquí).
*/

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdlib>   // std::atof, std::atoi
#include <omp.h>     // temporizador

using namespace std;

// ====== Valores por defecto ======
static const int   DEFAULT_X_DATA     = 4000;   // para X_data.csv
static const float DEFAULT_EPSILON    = 0.03f;
static const int   DEFAULT_MIN_SAMPLE = 10;

// ========================= Utilidades =========================
static inline float dist2(float xi, float yi, float xj, float yj) {
    float dx = xi - xj;
    float dy = yi - yj;
    return dx*dx + dy*dy;
}
static inline void ltrim(string& s){
    while (!s.empty() && (s.front()==' ' || s.front()=='\t')) s.erase(s.begin());
}
static inline void rtrim(string& s){
    while (!s.empty() && (s.back()==' ' || s.back()=='\t' || s.back()=='\r')) s.pop_back();
}

// ========================= Programa principal =================
int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // ------ 0) Argumentos ------
    int   x_data     = (argc >= 2) ? atoi(argv[1]) : DEFAULT_X_DATA;
    float EPSILON    = (argc >= 3) ? static_cast<float>(atof(argv[2])) : DEFAULT_EPSILON;
    int   MIN_SAMPLES= (argc >= 4) ? atoi(argv[3]) : DEFAULT_MIN_SAMPLE;

    // Nombres de archivos basados en X
    ostringstream in_ss, out_ss;
    in_ss  << "./" << x_data << "_data.csv";
    out_ss << "./" << x_data << "_results.csv";
    const string IN_FILE  = in_ss.str();
    const string OUT_FILE = out_ss.str();

    // ------------------------- 1) Conteo de filas ----------------------------
    ifstream finCount(IN_FILE.c_str());
    if (!finCount) {
        cerr << "ERROR: No pude abrir el archivo de entrada: " << IN_FILE << "\n";
        return 1;
    }
    long long int N = 0;
    {
        string linea;
        while (getline(finCount, linea)) {
            if (linea.empty()) continue;
            if (linea.find(',') == string::npos) continue;
            N++;
        }
    }
    finCount.close();
    if (N <= 0) {
        cerr << "ERROR: No hay datos válidos en " << IN_FILE << "\n";
        return 1;
    }

    // ------------------------- 2) Reserva de memoria ------------------------
    float* X = new (nothrow) float[N];
    float* Y = new (nothrow) float[N];
    int*   neighbors = new (nothrow) int[N];
    char*  isCore    = new (nothrow) char[N];
    int*   label     = new (nothrow) int[N];

    if (!X || !Y || !neighbors || !isCore || !label) {
        cerr << "ERROR: Memoria insuficiente para N=" << N << "\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }

    // ------------------------- 3) Parseo (formato profesor) -----------------
    ifstream fin(IN_FILE.c_str());
    if (!fin) {
        cerr << "ERROR: No pude reabrir " << IN_FILE << " para parsear\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }
    {
        string linea;
        long long int i = 0;
        while (getline(fin, linea)) {
            if (linea.empty()) continue;
            if (!linea.empty() && linea.back() == '\r') linea.pop_back();

            stringstream ss(linea);
            string sx, sy;
            if (!getline(ss, sx, ',')) continue;
            if (!getline(ss, sy)) continue;

            ltrim(sx); rtrim(sx);
            ltrim(sy); rtrim(sy);
            if (sx.empty() || sy.empty()) continue;

            float xi = static_cast<float>(std::atof(sx.c_str()));
            float yi = static_cast<float>(std::atof(sy.c_str()));

            X[i] = xi;
            Y[i] = yi;
            i++;
        }
        if (i == 0) {
            cerr << "ERROR: No se pudieron parsear puntos válidos en " << IN_FILE << "\n";
            delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
            fin.close();
            return 1;
        }
        if (i < N) N = i; // ajusta N a lo realmente leído
    }
    fin.close();

    // ------------------------- 4) Cálculo O(N^2) ----------------------------
    const float eps2 = EPSILON * EPSILON;
    double t0 = omp_get_wtime();

    // 4.1 Conteo de vecinos (sin auto-distancias)
    for (long long int i = 0; i < N; ++i) {
        int c = 0;
        float xi = X[i], yi = Y[i];
        for (long long int j = 0; j < N; ++j) {
            if (i == j) continue;
            if (dist2(xi, yi, X[j], Y[j]) <= eps2) c++;
        }
        neighbors[i] = c;
    }

    // 4.2 Etiquetado inicial: core (1) o ruido (0)
    long long int numCores = 0;
    for (long long int i = 0; i < N; ++i) {
        if (neighbors[i] >= MIN_SAMPLES) {
            isCore[i] = 1;
            label[i]  = 1;
            numCores++;
        } else {
            isCore[i] = 0;
            label[i]  = 0;
        }
    }

    // 4.3 Rescate: ruido -> 1 si está a ε de algún core
    if (numCores > 0) {
        for (long long int i = 0; i < N; ++i) {
            if (label[i] == 0) {
                float xi = X[i], yi = Y[i];
                for (long long int j = 0; j < N; ++j) {
                    if (!isCore[j]) continue;
                    if (dist2(xi, yi, X[j], Y[j]) <= eps2) {
                        label[i] = 1;
                        break;
                    }
                }
            }
        }
    }

    double t1 = omp_get_wtime();

    // ------------------------- 5) Escritura de salida ------------------------
    ofstream fout(OUT_FILE.c_str(), ios::out | ios::trunc);
    if (!fout) {
        cerr << "ERROR: No pude abrir el archivo de salida: " << OUT_FILE << "\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }
    for (long long int i = 0; i < N; ++i) {
        fout << X[i] << "," << Y[i] << "," << label[i] << "\n";
    }
    fout.close();

    // ------------------------- 6) Métrica de tiempo --------------------------
    cout << "Tiempo_total_s: " << (t1 - t0) << "\n";
    cout << "Puntos: " << N
         << " | Cores_detectados: " << numCores
         << " | IN: " << IN_FILE
         << " | OUT: " << OUT_FILE << "\n";

    // ------------------------- 7) Limpieza -----------------------------------
    delete[] X;
    delete[] Y;
    delete[] neighbors;
    delete[] isCore;
    delete[] label;

    return 0;
}
