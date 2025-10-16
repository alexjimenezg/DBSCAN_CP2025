/*
  DBSCAN (detección de ruido) — Paralelo P1 (matriz completa) con argumentos
  --------------------------------------------------------------------------
  Uso:
    dbscan_parallel1.exe <X> <epsilon> <min_samples> <threads>
    Ejemplo:
      dbscan_parallel1.exe 4000 0.03 10 12
        -> lee ./4000_data.csv y escribe ./4000_results.csv usando 12 hilos
*/

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdlib>   // atof, atoi
#include <omp.h>

using namespace std;

// ===== Defaults =====
static const int   DEFAULT_X_DATA     = 4000;
static const float DEFAULT_EPSILON    = 0.03f;
static const int   DEFAULT_MIN_SAMPLE = 10;
static const int   DEFAULT_THREADS    = 8;

// ===== Utilidades =====
static inline float dist2(float xi, float yi, float xj, float yj){
    float dx = xi - xj, dy = yi - yj;
    return dx*dx + dy*dy;
}
static inline void ltrim(string& s){
    while(!s.empty() && (s.front()==' ' || s.front()=='\t')) s.erase(s.begin());
}
static inline void rtrim(string& s){
    while(!s.empty() && (s.back()==' ' || s.back()=='\t' || s.back()=='\r')) s.pop_back();
}

int main(int argc, char** argv){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // --------- Args ---------
    int   x_data         = (argc >= 2) ? atoi(argv[1]) : DEFAULT_X_DATA;
    float EPSILON        = (argc >= 3) ? static_cast<float>(atof(argv[2])) : DEFAULT_EPSILON;
    int   MIN_SAMPLES    = (argc >= 4) ? atoi(argv[3]) : DEFAULT_MIN_SAMPLE;
    int   NUMBER_THREADS = (argc >= 5) ? atoi(argv[4]) : DEFAULT_THREADS;

    // Archivos
    ostringstream in_ss, out_ss;
    in_ss  << "./" << x_data << "_data.csv";
    out_ss << "./" << x_data << "_results.csv";
    const string IN_FILE  = in_ss.str();
    const string OUT_FILE = out_ss.str();

    // --------- 1) Conteo de filas ----------
    ifstream finCount(IN_FILE.c_str());
    if(!finCount){
        cerr << "ERROR: No pude abrir el archivo de entrada: " << IN_FILE << "\n";
        return 1;
    }
    long long int N = 0;
    {
        string linea;
        while(getline(finCount, linea)){
            if(linea.empty()) continue;
            if(linea.find(',') == string::npos) continue;
            N++;
        }
    }
    finCount.close();
    if(N <= 0){
        cerr << "ERROR: No hay datos válidos en " << IN_FILE << "\n";
        return 1;
    }

    // --------- 2) Reserva ----------
    float* X = new (nothrow) float[N];
    float* Y = new (nothrow) float[N];
    int*   neighbors = new (nothrow) int[N];
    char*  isCore    = new (nothrow) char[N];
    int*   label     = new (nothrow) int[N];
    if(!X || !Y || !neighbors || !isCore || !label){
        cerr << "ERROR: Memoria insuficiente para N=" << N << "\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }

    // --------- 3) Parseo ----------
    ifstream fin(IN_FILE.c_str());
    if(!fin){
        cerr << "ERROR: No pude reabrir " << IN_FILE << " para parsear\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }
    {
        string linea;
        long long int i = 0;
        while(getline(fin, linea)){
            if(linea.empty()) continue;
            if(!linea.empty() && linea.back()=='\r') linea.pop_back();

            stringstream ss(linea);
            string sx, sy;
            if(!getline(ss, sx, ',')) continue;
            if(!getline(ss, sy)) continue;

            ltrim(sx); rtrim(sx);
            ltrim(sy); rtrim(sy);
            if(sx.empty() || sy.empty()) continue;

            float xi = static_cast<float>(atof(sx.c_str()));
            float yi = static_cast<float>(atof(sy.c_str()));
            X[i] = xi; Y[i] = yi;
            i++;
        }
        if(i == 0){
            cerr << "ERROR: No se pudieron parsear puntos válidos en " << IN_FILE << "\n";
            delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
            fin.close();
            return 1;
        }
        if(i < N) N = i;
    }
    fin.close();

    // --------- 4) Cálculo paralelo (matriz completa) ----------
    const float eps2 = EPSILON * EPSILON;
    int chunk_size = (N / NUMBER_THREADS > 0) ? int(N / NUMBER_THREADS) : 1;
    omp_set_num_threads(NUMBER_THREADS);

    // Inicializa vecinos
    for(long long int i=0;i<N;++i) neighbors[i]=0;

    double t0 = omp_get_wtime();

    long long int numCores = 0; // reducción más adelante

    // == Región paralela única (estilo profesor) ==
    #pragma omp parallel shared(X,Y,neighbors,isCore,label,N,eps2,chunk_size,MIN_SAMPLES) reduction(+:numCores)
    {
        long long int i, j;

        // 4.1 Conteo de vecinos
        #pragma omp for schedule(static, chunk_size)
        for(i = 0; i < N; ++i){
            int c = 0;
            float xi = X[i], yi = Y[i];
            for(j = 0; j < N; ++j){
                if(i == j) continue;
                if(dist2(xi, yi, X[j], Y[j]) <= eps2) c++;
            }
            neighbors[i] = c;
        }

        #pragma omp barrier

        // 4.2 Etiquetado core/ruido
        #pragma omp for schedule(static, chunk_size)
        for(i = 0; i < N; ++i){
            if(neighbors[i] >= MIN_SAMPLES){
                isCore[i] = 1;
                label[i]  = 1;
                numCores += 1;
            }else{
                isCore[i] = 0;
                label[i]  = 0;
            }
        }

        #pragma omp barrier

        // 4.3 Rescate: comparar solo contra núcleos
        if(numCores > 0){
            // Para evitar construir core_idx fuera, hacemos un barrido directo
            // pero filtrando con isCore (acceso en caché aceptable).
            #pragma omp for schedule(static, chunk_size)
            for(i = 0; i < N; ++i){
                if(label[i] == 0){
                    float xi = X[i], yi = Y[i];
                    for(j = 0; j < N; ++j){
                        if(!isCore[j]) continue;
                        if(dist2(xi, yi, X[j], Y[j]) <= eps2){
                            label[i] = 1; // rescatado
                            break;
                        }
                    }
                }
            }
        }
    } // fin región paralela

    double t1 = omp_get_wtime();

    // --------- 5) Escritura ----------
    ofstream fout(OUT_FILE.c_str(), ios::out | ios::trunc);
    if(!fout){
        cerr << "ERROR: No pude abrir el archivo de salida: " << OUT_FILE << "\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }
    for(long long int i = 0; i < N; ++i){
        fout << X[i] << "," << Y[i] << "," << label[i] << "\n";
    }
    fout.close();

    // --------- 6) Métricas ----------
    cout << "Tiempo_total_s: " << (t1 - t0) << "\n";
    cout << "Puntos: " << N
         << " | Cores_detectados: " << numCores
         << " | Threads: " << NUMBER_THREADS
         << " | chunk(static): " << chunk_size
         << " | IN: " << IN_FILE
         << " | OUT: " << OUT_FILE << "\n";

    // --------- 7) Limpieza ----------
    delete[] X;
    delete[] Y;
    delete[] neighbors;
    delete[] isCore;
    delete[] label;

    return 0;
}


