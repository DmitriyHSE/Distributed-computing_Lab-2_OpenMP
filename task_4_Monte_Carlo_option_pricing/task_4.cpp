#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <iomanip>
#include <omp.h>
#include <cmath>
#include <mkl_vsl.h>

using namespace std;

struct parameters{
    double S_0; // start price
    double K; // strike price
    double r; // interest rate
    double sigma; // volatility
    double T; // Time in years
};

vector<double> generate_rand(bool gen_flag, int N){
    VSLStreamStatePtr stream;
    
    if (gen_flag == 0){ // MCG59 (pseudorandom)
        const MKL_UINT seed = 77;
        vslNewStream(&stream, VSL_BRNG_MCG59, seed);
    }
    else { // Sobol (quasirandom)
        vslNewStream(&stream, VSL_BRNG_SOBOL, 1); // 1 dimension
    }
    vector<double> random_vals(N);
    vdRngGaussian(
        VSL_RNG_METHOD_GAUSSIAN_ICDF, // inverse of the comulative distrib. func.
        stream,
        N,
        random_vals.data(),
        0.0,                             // mean
        1.0);                           // sigma
    vslDeleteStream(&stream);

    return random_vals;
}

double monte_carlo(const parameters& P, const vector<double>& Z, int N, int thread_count){
    
    double P_sum = 0.0; // Sum of all returns
    double a = (P.r - P.sigma * P.sigma / 2.0) * P.T;
    double b = P.sigma * sqrt(P.T);

    omp_set_dynamic(0);
    # pragma omp parallel for num_threads(thread_count) reduction (+: P_sum)
        for (int i = 0; i < N; ++i){
            
            double S_T = P.S_0 * exp(a + b * Z[i]);
            double P_loc = max(S_T - P.K, 0.0);
            P_sum += P_loc;
        }

    double C_cap = exp(-P.r * P.T) * P_sum / N;

    return C_cap;
}

double F(double x){
    // Standard normal distribution function
    return 0.5 * erfc(-x/sqrt(2.0));
}

double black_scholes(parameters& P){
    double d_1 = (log(P.S_0 / P.K) + (P.r + pow(P.sigma, 2) / 2.0) * P.T) / (P.sigma * sqrt(P.T));
    double d_2 = d_1 - P.sigma * sqrt(P.T);
    double C = P.S_0 * F(d_1) - P.K * exp(-P.r * P.T) * F(d_2);
    
    return C; 
}

void save_results(const vector<double> results){
    string gen_name = (results[2] == 0) ? "MCG59" : "Sobol";
    ofstream file("output.csv", ios::app);

    file << setprecision(15);
    file << results[0] << ";"
         << results[1] << ";"
         << gen_name << ";"
         << results[3] << ";"
         << results[4] << ";"
         << results[5] << ";"
         << results[6] << ";"
         << results[7] << "\n";

}

int main(int argc, char** argv) {
    // start program
    double t0 = omp_get_wtime();

    vector<parameters> Params;

    if (argc != 4){
        cerr << "Wrong number of args" << endl;
        return 1;
    }

    // Arguments: N, num_thread, gen_id
    int N = strtol(argv[1], NULL, 10); // num of random iterations
    int thread_count = strtol(argv[2], NULL, 10); 
    int g_flag = std::stoi(argv[3], NULL);
    bool gen_flag = (g_flag != 0); // Rand generators: MCG59 = 0, Sobol = 1

    // Read input file and write params to vector
    ifstream file("input.txt");
    vector<string> lines;
    string line;
    while (getline(file, line)) {
        istringstream iss(line);
        parameters p{};
        if (iss >> p.S_0 >> p.K >> p.r >> p.sigma >> p.T){
            Params.push_back(p);
        }
    }

    // Validate input
    if (Params.empty() || N <= 0 || thread_count <= 0) {
        cerr << "Invalid input parameters" << endl;
        return 1;
    }

    // Generate N random numbers
    vector<double> Z = generate_rand(gen_flag, N);

    // start parallel computing
    double t1 = omp_get_wtime();

    // Computing price of the option (Monte-Carlo)
    double C_cap = monte_carlo(Params[0], Z, N, thread_count);
    
    // stop parallel computing
    double t2 = omp_get_wtime();

    // Analytical price (Black-Sholes):
    double C = black_scholes(Params[0]);

    // Count loss
    double E_N = abs(C_cap - C);

    // stop program
    double t3 = omp_get_wtime();

    // Count timestamps
    double time_parallel = t2 - t1;
    double time_total = t3 - t0;

    // Save results in csv:
    vector<double> results = 
    {static_cast<double>(N), 
    static_cast<double>(thread_count),
    static_cast<double>(gen_flag), 
    C_cap, 
    C, 
    E_N, 
    time_parallel, 
    time_total};

    save_results(results);

    return 0;
}

// Compile - ctrl + shift + B
// Exec - .\task_4.exe params...