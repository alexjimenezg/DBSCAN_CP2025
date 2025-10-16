/*
  DBSCAN (detección de ruido) — Paralelo por cuadrantes (2x2) + schedule(dynamic)
  ------------------------------------------------------------------------------
  Uso:
    dbscan_quadrants.exe <X> <epsilon> <min_samples> [threads]
  Ejemplo:
    dbscan_quadrants.exe 4000 0.03 10 8
      -> lee ./4000_data.csv y escribe ./4000_results.csv con 8 hilos

  Idea:
    - Partimos el plano en 4 cuadrantes usando los puntos medios (mx, my) del bounding box.
    - Para cada punto i:
        * Comparamos contra puntos de su propio cuadrante.
        * Si |x_i - mx| <= epsilon, también contra el cuadrante del otro lado vertical.
        * Si |y_i - my| <= epsilon, también contra el cuadrante del otro lado horizontal.
        * Si ambas condiciones, también contra el cuadrante diagonal.
      Así respetamos vecinos “al otro lado de la frontera” sin comparar contra toda la matriz.
    - Usamos OpenMP con schedule(dynamic, chunk) para balancear si hay zonas con costos distintos.

  Notas:
    - Estilo de clase: new[]/delete[], lectura con ifstream+stringstream+atof.
    - omp_set_num_threads(threads) si se pasa en argv[4].
    - Salida: ./X_results.csv (x,y,label) sin encabezado.
*/

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdlib>   // atof, atoi
#include <cmath>
#include <omp.h>

using namespace std;

// Defaults
static const int   DEFAULT_X_DATA     = 4000;
static const float DEFAULT_EPSILON    = 0.03f;
static const int   DEFAULT_MIN_SAMPLE = 10;
static const int   DEFAULT_THREADS    = 12;

// Utilidades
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

// Mapeo de cuadrante: 0:(<=mx,<=my)  1:(>mx,<=my)  2:(<=mx,>my)  3:(>mx,>my)
static inline int quadrant_of(float x, float y, float mx, float my){
    int qx = (x > mx) ? 1 : 0;
    int qy = (y > my) ? 1 : 0;
    // qy=0 -> fila inferior; qy=1 -> superior. qx=0 -> izquierda; qx=1 -> derecha
    // índice: qx + 2*qy ? No: queremos 0,1 en y<=my; 2,3 en y>my
    // Usamos: (qy==0 ? (qx==0 ? 0 : 1) : (qx==0 ? 2 : 3))
    if(qy==0) return (qx==0)?0:1;
    else      return (qx==0)?2:3;
}

int main(int argc, char** argv){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // Args
    int   x_data       = (argc >= 2) ? atoi(argv[1]) : DEFAULT_X_DATA;
    float EPSILON      = (argc >= 3) ? static_cast<float>(atof(argv[2])) : DEFAULT_EPSILON;
    int   MIN_SAMPLES  = (argc >= 4) ? atoi(argv[3]) : DEFAULT_MIN_SAMPLE;
    int   NUMBER_THREADS = (argc >= 5) ? atoi(argv[4]) : DEFAULT_THREADS;

    // Archivos
    ostringstream in_ss, out_ss;
    in_ss  << "./" << x_data << "_data.csv";
    out_ss << "./" << x_data << "_results.csv";
    const string IN_FILE  = in_ss.str();
    const string OUT_FILE = out_ss.str();

    // 1) Conteo de filas
    ifstream finCount(IN_FILE.c_str());
    if(!finCount){
        cerr << "ERROR: No pude abrir: " << IN_FILE << "\n";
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
    if(N<=0){
        cerr << "ERROR: CSV vacío o inválido\n";
        return 1;
    }

    // 2) Reserva
    float* X = new (nothrow) float[N];
    float* Y = new (nothrow) float[N];
    int*   neighbors = new (nothrow) int[N];
    char*  isCore    = new (nothrow) char[N];
    int*   label     = new (nothrow) int[N];
    if(!X || !Y || !neighbors || !isCore || !label){
        cerr << "ERROR: Memoria insuficiente\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }

    // 3) Parseo y bounding box
    ifstream fin(IN_FILE.c_str());
    if(!fin){
        cerr << "ERROR: No pude reabrir: " << IN_FILE << "\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }
    float minx=+1e30f, maxx=-1e30f, miny=+1e30f, maxy=-1e30f;
    {
        string linea; long long int i=0;
        while(getline(fin, linea)){
            if(linea.empty()) continue;
            if(!linea.empty() && linea.back()=='\r') linea.pop_back();

            stringstream ss(linea);
            string sx, sy;
            if(!getline(ss, sx, ',')) continue;
            if(!getline(ss, sy)) continue;
            ltrim(sx); rtrim(sx); ltrim(sy); rtrim(sy);
            if(sx.empty() || sy.empty()) continue;

            float xi = static_cast<float>(atof(sx.c_str()));
            float yi = static_cast<float>(atof(sy.c_str()));
            X[i]=xi; Y[i]=yi; i++;

            if(xi<minx) minx=xi; if(xi>maxx) maxx=xi;
            if(yi<miny) miny=yi; if(yi>maxy) maxy=yi;
        }
        if(i==0){
            cerr << "ERROR: No se pudieron parsear puntos válidos\n";
            delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
            fin.close();
            return 1;
        }
        if(i<N) N=i;
    }
    fin.close();

    const float mx = 0.5f*(minx+maxx);
    const float my = 0.5f*(miny+maxy);
    const float eps2 = EPSILON*EPSILON;

    // 4) Particionamiento en 4 cuadrantes (listas de índices por cuadrante)
    // Primero contamos cuántos van a cada cuadrante
    long long c0=0,c1=0,c2=0,c3=0;
    int* qid = new (nothrow) int[N]; // cuadrante de cada punto
    if(!qid){
        cerr<<"ERROR: memoria qid\n";
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }
    for(long long i=0;i<N;++i){
        int q = quadrant_of(X[i], Y[i], mx, my);
        qid[i]=q;
        if(q==0) c0++; else if(q==1) c1++; else if(q==2) c2++; else c3++;
    }
    int* idx0 = (c0>0)? new (nothrow) int[c0] : nullptr;
    int* idx1 = (c1>0)? new (nothrow) int[c1] : nullptr;
    int* idx2 = (c2>0)? new (nothrow) int[c2] : nullptr;
    int* idx3 = (c3>0)? new (nothrow) int[c3] : nullptr;
    if((c0>0 && !idx0) || (c1>0 && !idx1) || (c2>0 && !idx2) || (c3>0 && !idx3)){
        cerr<<"ERROR: memoria índices por cuadrante\n";
        delete[] qid; delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        delete[] idx0; delete[] idx1; delete[] idx2; delete[] idx3;
        return 1;
    }
    long long k0=0,k1=0,k2=0,k3=0;
    for(long long i=0;i<N;++i){
        switch(qid[i]){
            case 0: idx0[k0++]=int(i); break;
            case 1: idx1[k1++]=int(i); break;
            case 2: idx2[k2++]=int(i); break;
            case 3: idx3[k3++]=int(i); break;
        }
    }

    // 5) Conteo de vecinos con schedule(dynamic)
    // Para cada punto i, comparamos:
    //  - Siempre contra su propio cuadrante.
    //  - Si |x-mx|<=epsilon -> también contra cuadrante del otro lado vertical.
    //  - Si |y-my|<=epsilon -> también contra cuadrante del otro lado horizontal.
    //  - Si ambas -> contra el diagonal también.
    for(long long i=0;i<N;++i) neighbors[i]=0;

    int chunk = (N/(NUMBER_THREADS*8)>0)? int(N/(NUMBER_THREADS*8)) : 1;
    omp_set_num_threads(NUMBER_THREADS);

    double t0 = omp_get_wtime();

    #pragma omp parallel shared(X,Y,neighbors,N,idx0,idx1,idx2,idx3,k0,k1,k2,k3,qid,mx,my,eps2,EPSILON,chunk) default(none)
    {
        long long i;
        #pragma omp for schedule(dynamic, chunk)
        for(i=0;i<N;++i){
            int q = qid[i];
            float xi = X[i], yi = Y[i];
            int cnt = 0;

            // helper lambda-like macros (sin C++11)
            auto scan_list = [&](const int* L, long long Llen){
                for(long long t=0;t<Llen;++t){
                    int j = L[t];
                    if(j==i) continue;
                    if(dist2(xi, yi, X[j], Y[j]) <= eps2) cnt++;
                }
            };

            // propio cuadrante
            if(q==0 && k0>0) scan_list(idx0,k0);
            else if(q==1 && k1>0) scan_list(idx1,k1);
            else if(q==2 && k2>0) scan_list(idx2,k2);
            else if(q==3 && k3>0) scan_list(idx3,k3);

            // ¿cruza vertical?
            bool crossV = (std::fabs(xi - mx) <= EPSILON);
            // ¿cruza horizontal?
            bool crossH = (std::fabs(yi - my) <= EPSILON);

            // vertical: cuadrante del otro lado en X (misma fila Y)
            if(crossV){
                if(q==0 && k1>0) scan_list(idx1,k1); // 0 -> 1
                if(q==1 && k0>0) scan_list(idx0,k0); // 1 -> 0
                if(q==2 && k3>0) scan_list(idx3,k3); // 2 -> 3
                if(q==3 && k2>0) scan_list(idx2,k2); // 3 -> 2
            }
            // horizontal: cuadrante del otro lado en Y (misma columna X)
            if(crossH){
                if(q==0 && k2>0) scan_list(idx2,k2); // 0 -> 2
                if(q==2 && k0>0) scan_list(idx0,k0); // 2 -> 0
                if(q==1 && k3>0) scan_list(idx3,k3); // 1 -> 3
                if(q==3 && k1>0) scan_list(idx1,k1); // 3 -> 1
            }
            // diagonal: sólo si cruza ambas
            if(crossV && crossH){
                if(q==0 && k3>0) scan_list(idx3,k3); // 0 -> 3
                if(q==3 && k0>0) scan_list(idx0,k0); // 3 -> 0
                if(q==1 && k2>0) scan_list(idx2,k2); // 1 -> 2
                if(q==2 && k1>0) scan_list(idx1,k1); // 2 -> 1
            }

            neighbors[i]=cnt;
        }
    }

    // 6) Etiquetado core/ruido (paralelo, dynamic)
    long long numCores = 0;
    #pragma omp parallel shared(neighbors,isCore,label,N,MIN_SAMPLES,chunk) reduction(+:numCores) default(none)
    {
        long long i;
        #pragma omp for schedule(dynamic, chunk)
        for(i=0;i<N;++i){
            if(neighbors[i] >= MIN_SAMPLES){
                isCore[i]=1; label[i]=1; numCores+=1;
            }else{
                isCore[i]=0; label[i]=0;
            }
        }
    }

    // 7) Rescate (paralelo, dynamic) usando misma lógica de vecindad por cuadrantes
    if(numCores>0){
        #pragma omp parallel shared(X,Y,label,isCore,qid,idx0,idx1,idx2,idx3,k0,k1,k2,k3,N,mx,my,eps2,EPSILON,chunk) default(none)
        {
            long long i;
            #pragma omp for schedule(dynamic, chunk)
            for(i=0;i<N;++i){
                if(label[i]==0){
                    int q = qid[i];
                    float xi=X[i], yi=Y[i];

                    auto scan_core = [&](const int* L, long long Llen){
                        for(long long t=0;t<Llen;++t){
                            int j=L[t];
                            if(!isCore[j]) continue;
                            if(dist2(xi, yi, X[j], Y[j]) <= eps2){ label[i]=1; break; }
                        }
                    };

                    // propio
                    if(q==0 && k0>0){ scan_core(idx0,k0); if(label[i]) continue; }
                    else if(q==1 && k1>0){ scan_core(idx1,k1); if(label[i]) continue; }
                    else if(q==2 && k2>0){ scan_core(idx2,k2); if(label[i]) continue; }
                    else if(q==3 && k3>0){ scan_core(idx3,k3); if(label[i]) continue; }

                    bool crossV = (std::fabs(xi-mx) <= EPSILON);
                    bool crossH = (std::fabs(yi-my) <= EPSILON);

                    if(crossV){
                        if(q==0 && k1>0){ scan_core(idx1,k1); if(label[i]) continue; }
                        if(q==1 && k0>0){ scan_core(idx0,k0); if(label[i]) continue; }
                        if(q==2 && k3>0){ scan_core(idx3,k3); if(label[i]) continue; }
                        if(q==3 && k2>0){ scan_core(idx2,k2); if(label[i]) continue; }
                    }
                    if(crossH){
                        if(q==0 && k2>0){ scan_core(idx2,k2); if(label[i]) continue; }
                        if(q==2 && k0>0){ scan_core(idx0,k0); if(label[i]) continue; }
                        if(q==1 && k3>0){ scan_core(idx3,k3); if(label[i]) continue; }
                        if(q==3 && k1>0){ scan_core(idx1,k1); if(label[i]) continue; }
                    }
                    if(crossV && crossH){
                        if(q==0 && k3>0){ scan_core(idx3,k3); if(label[i]) continue; }
                        if(q==3 && k0>0){ scan_core(idx0,k0); if(label[i]) continue; }
                        if(q==1 && k2>0){ scan_core(idx2,k2); if(label[i]) continue; }
                        if(q==2 && k1>0){ scan_core(idx1,k1); if(label[i]) continue; }
                    }
                }
            }
        }
    }

    double t1 = omp_get_wtime();

    // 8) Escritura
    ofstream fout(OUT_FILE.c_str(), ios::out | ios::trunc);
    if(!fout){
        cerr<<"ERROR: No pude abrir salida: "<<OUT_FILE<<"\n";
        delete[] qid; delete[] idx0; delete[] idx1; delete[] idx2; delete[] idx3;
        delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;
        return 1;
    }
    for(long long i=0;i<N;++i) fout<<X[i]<<","<<Y[i]<<","<<label[i]<<"\n";
    fout.close();

    cout<<"Tiempo_total_s: "<<(t1-t0)<<"\n";
    cout<<"Puntos: "<<N<<" | Cores: "<<numCores
        <<" | Threads: "<<NUMBER_THREADS
        <<" | chunk(dynamic): "<<chunk
        <<" | IN: "<<IN_FILE<<" | OUT: "<<OUT_FILE<<"\n";

    // Limpieza
    delete[] qid; delete[] idx0; delete[] idx1; delete[] idx2; delete[] idx3;
    delete[] X; delete[] Y; delete[] neighbors; delete[] isCore; delete[] label;

    return 0;
}
