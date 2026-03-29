#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <direct.h>
#include <fstream>
#include <iomanip>
#include <io.h>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <windows.h>

#include <omp.h>

namespace {

struct Matrix {
    std::size_t size;
    std::vector<double> data;

    Matrix() : size(0) {}

    explicit Matrix(std::size_t n, double value = 0.0) : size(n), data(n * n, value) {}

    double& at(std::size_t row, std::size_t col) {
        return data[row * size + col];
    }

    const double& at(std::size_t row, std::size_t col) const {
        return data[row * size + col];
    }
};

struct Options {
    bool benchmarkMode;
    int threads;
    int cores;
    std::string inputDirectory;
    std::string resultDirectory;
    std::string benchmarkOutputPath;
    std::vector<std::string> positional;

    Options()
        : benchmarkMode(false),
          threads(0),
          cores(0),
          inputDirectory("test_data"),
          resultDirectory("result"),
          benchmarkOutputPath("result\\benchmark_data.txt") {}
};

struct RunMetrics {
    std::size_t size;
    int requestedThreads;
    int requestedCores;
    int actualThreads;
    int actualCores;
    long long elapsedMicroseconds;
    unsigned long long operationCount;
};

struct AffinityGuard {
    HANDLE process;
    DWORD_PTR originalMask;
    bool active;

    AffinityGuard() : process(GetCurrentProcess()), originalMask(0), active(false) {}

    ~AffinityGuard() {
        if (active) {
            SetProcessAffinityMask(process, originalMask);
        }
    }
};

int parsePositiveInt(const std::string& value, const std::string& optionName) {
    std::istringstream input(value);
    int parsed = 0;
    input >> parsed;
    if (!input || !input.eof() || parsed <= 0) {
        throw std::runtime_error("Invalid value for " + optionName + ": " + value);
    }
    return parsed;
}

Options parseOptions(int argc, char* argv[]) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];

        if (argument == "--benchmark") {
            options.benchmarkMode = true;
            continue;
        }

        if (argument == "--threads") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value after --threads");
            }
            options.threads = parsePositiveInt(argv[++i], "--threads");
            continue;
        }

        if (argument == "--cores") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value after --cores");
            }
            options.cores = parsePositiveInt(argv[++i], "--cores");
            continue;
        }

        if (argument == "--input-dir") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value after --input-dir");
            }
            options.inputDirectory = argv[++i];
            continue;
        }

        if (argument == "--result-dir") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value after --result-dir");
            }
            options.resultDirectory = argv[++i];
            continue;
        }

        if (argument == "--benchmark-output") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value after --benchmark-output");
            }
            options.benchmarkOutputPath = argv[++i];
            continue;
        }

        options.positional.push_back(argument);
    }

    return options;
}

Matrix readMatrix(const std::string& path) {
    std::ifstream input(path.c_str());
    if (!input) {
        throw std::runtime_error("Failed to open file: " + path);
    }

    std::size_t n = 0;
    input >> n;
    if (!input || n == 0) {
        throw std::runtime_error("Invalid matrix size in file: " + path);
    }

    Matrix matrix(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            input >> matrix.at(i, j);
            if (!input) {
                throw std::runtime_error("Not enough matrix values in file: " + path);
            }
        }
    }

    double extra = 0.0;
    if (input >> extra) {
        throw std::runtime_error("Unexpected extra data in file: " + path);
    }

    return matrix;
}

void writeMatrix(const std::string& path, const Matrix& matrix) {
    std::ofstream output(path.c_str());
    if (!output) {
        throw std::runtime_error("Failed to create file: " + path);
    }

    output << matrix.size << '\n';
    output << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < matrix.size; ++i) {
        for (std::size_t j = 0; j < matrix.size; ++j) {
            output << matrix.at(i, j);
            if (j + 1 != matrix.size) {
                output << ' ';
            }
        }
        output << '\n';
    }
}

Matrix transposeMatrix(const Matrix& matrix) {
    Matrix transposed(matrix.size);
    for (std::size_t i = 0; i < matrix.size; ++i) {
        for (std::size_t j = 0; j < matrix.size; ++j) {
            transposed.at(j, i) = matrix.at(i, j);
        }
    }
    return transposed;
}

unsigned int countSetBits(DWORD_PTR value) {
    unsigned int count = 0;
    while (value != 0) {
        count += static_cast<unsigned int>(value & 1);
        value >>= 1;
    }
    return count;
}

DWORD_PTR buildAffinityMask(DWORD_PTR availableMask, int requestedCores) {
    if (requestedCores <= 0) {
        return availableMask;
    }

    DWORD_PTR selectedMask = 0;
    int selected = 0;
    const int bitCount = static_cast<int>(sizeof(DWORD_PTR) * 8);
    for (int bit = 0; bit < bitCount && selected < requestedCores; ++bit) {
        const DWORD_PTR candidate = static_cast<DWORD_PTR>(1) << bit;
        if ((availableMask & candidate) != 0) {
            selectedMask |= candidate;
            ++selected;
        }
    }

    return selectedMask == 0 ? availableMask : selectedMask;
}

int applyCoreLimit(AffinityGuard* guard, int requestedCores) {
    DWORD_PTR processMask = 0;
    DWORD_PTR systemMask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &processMask, &systemMask)) {
        throw std::runtime_error("GetProcessAffinityMask failed.");
    }

    guard->originalMask = processMask;
    const DWORD_PTR limitedMask = buildAffinityMask(processMask, requestedCores);
    if (limitedMask != processMask) {
        if (!SetProcessAffinityMask(GetCurrentProcess(), limitedMask)) {
            throw std::runtime_error("SetProcessAffinityMask failed.");
        }
        guard->active = true;
    }

    return static_cast<int>(countSetBits(limitedMask));
}

Matrix multiplyMatricesOpenMP(const Matrix& a,
                              const Matrix& b,
                              int requestedThreads,
                              int* actualThreads) {
    if (a.size == 0 || b.size == 0 || a.size != b.size) {
        throw std::runtime_error("Matrices must be square and have the same size.");
    }

    const Matrix bTransposed = transposeMatrix(b);
    Matrix result(a.size, 0.0);

    int usedThreads = requestedThreads > 0 ? requestedThreads : omp_get_max_threads();

#pragma omp parallel for num_threads(usedThreads) schedule(static)
    for (int i = 0; i < static_cast<int>(a.size); ++i) {
        if (actualThreads != NULL) {
            if (i == 0) {
                *actualThreads = omp_get_num_threads();
            }
        }

        for (std::size_t j = 0; j < a.size; ++j) {
            double sum = 0.0;
            const std::size_t rowOffset = static_cast<std::size_t>(i) * a.size;
            const std::size_t colOffset = j * a.size;
            for (std::size_t k = 0; k < a.size; ++k) {
                sum += a.data[rowOffset + k] * bTransposed.data[colOffset + k];
            }
            result.data[rowOffset + j] = sum;
        }
    }

    if (actualThreads != NULL && *actualThreads == 0) {
        *actualThreads = 1;
    }

    return result;
}

unsigned long long calculateOperationCount(std::size_t n) {
    return 2ULL * n * n * n - 1ULL * n * n;
}

bool endsWith(const std::string& value, const std::string& suffix) {
    if (value.size() < suffix.size()) {
        return false;
    }
    return value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::map<std::string, std::string> collectMatrices(const std::string& directory,
                                                   const std::string& prefix) {
    std::map<std::string, std::string> matrices;
    const std::string pattern = directory + "\\*.txt";

    struct _finddata_t fileInfo;
    intptr_t handle = _findfirst(pattern.c_str(), &fileInfo);
    if (handle == -1) {
        return matrices;
    }

    do {
        const std::string fileName = fileInfo.name;
        const std::string baseName = prefix + ".txt";
        const std::string indexedPrefix = prefix + "_";

        if (fileName == baseName) {
            matrices[""] = directory + "\\" + fileName;
            continue;
        }

        if (fileName.find(indexedPrefix) == 0 && endsWith(fileName, ".txt")) {
            const std::string suffix =
                fileName.substr(indexedPrefix.size(),
                                fileName.size() - indexedPrefix.size() - 4);
            matrices[suffix] = directory + "\\" + fileName;
        }
    } while (_findnext(handle, &fileInfo) == 0);

    _findclose(handle);
    return matrices;
}

void ensureDirectoryExists(const std::string& directory) {
    _mkdir(directory.c_str());
}

RunMetrics runMultiplication(const Matrix& a,
                             const Matrix& b,
                             int requestedThreads,
                             int requestedCores,
                             Matrix* result) {
    if (a.size != b.size) {
        throw std::runtime_error("Matrices must have the same size.");
    }

    AffinityGuard affinityGuard;
    const int actualCores = applyCoreLimit(&affinityGuard, requestedCores);

    int actualThreads = 0;
    const std::chrono::high_resolution_clock::time_point start =
        std::chrono::high_resolution_clock::now();
    Matrix computed = multiplyMatricesOpenMP(a, b, requestedThreads, &actualThreads);
    const std::chrono::high_resolution_clock::time_point finish =
        std::chrono::high_resolution_clock::now();

    if (result != NULL) {
        *result = computed;
    }

    RunMetrics metrics;
    metrics.size = a.size;
    metrics.requestedThreads = requestedThreads > 0 ? requestedThreads : actualThreads;
    metrics.requestedCores = requestedCores > 0 ? requestedCores : actualCores;
    metrics.actualThreads = actualThreads;
    metrics.actualCores = actualCores;
    metrics.elapsedMicroseconds =
        std::chrono::duration_cast<std::chrono::microseconds>(finish - start).count();
    metrics.operationCount = calculateOperationCount(a.size);
    return metrics;
}

void printStats(const std::string& resultPath, const RunMetrics& metrics) {
    std::cout << "Matrix size: " << metrics.size << "x" << metrics.size << '\n';
    if (!resultPath.empty()) {
        std::cout << "Result file: " << resultPath << '\n';
    }
    std::cout << "Requested threads: " << metrics.requestedThreads << '\n';
    std::cout << "Requested cores: " << metrics.requestedCores << '\n';
    std::cout << "Actual OpenMP threads: " << metrics.actualThreads << '\n';
    std::cout << "Active CPU cores: " << metrics.actualCores << '\n';
    std::cout << "Execution time: " << metrics.elapsedMicroseconds << " us\n";
    std::cout << "Task volume: " << metrics.operationCount << " arithmetic operations\n";
}

int processSinglePair(const std::string& matrixAPath,
                      const std::string& matrixBPath,
                      const std::string& resultPath,
                      int requestedThreads,
                      int requestedCores) {
    const Matrix a = readMatrix(matrixAPath);
    const Matrix b = readMatrix(matrixBPath);

    Matrix result;
    const RunMetrics metrics =
        runMultiplication(a, b, requestedThreads, requestedCores, &result);
    writeMatrix(resultPath, result);
    printStats(resultPath, metrics);
    return 0;
}

int processAllPairs(const std::string& inputDirectory,
                    const std::string& resultDirectory,
                    int requestedThreads,
                    int requestedCores) {
    const std::map<std::string, std::string> matricesA =
        collectMatrices(inputDirectory, "matrix_a");
    const std::map<std::string, std::string> matricesB =
        collectMatrices(inputDirectory, "matrix_b");

    if (matricesA.empty() || matricesB.empty()) {
        throw std::runtime_error("No matrix files were found in: " + inputDirectory);
    }

    ensureDirectoryExists(resultDirectory);

    std::size_t processed = 0;
    std::cout << "Batch mode\n";
    std::cout << "Input directory: " << inputDirectory << '\n';
    std::cout << "Result directory: " << resultDirectory << '\n';

    for (std::map<std::string, std::string>::const_iterator it = matricesA.begin();
         it != matricesA.end();
         ++it) {
        const std::string suffix = it->first;
        const std::map<std::string, std::string>::const_iterator matrixBIt =
            matricesB.find(suffix);

        if (matrixBIt == matricesB.end()) {
            std::cout << "Skipped: no matching matrix_b file for suffix '" << suffix << "'\n";
            continue;
        }

        const std::string resultName =
            suffix.empty() ? "result.txt" : "result_" + suffix + ".txt";
        const std::string resultPath = resultDirectory + "\\" + resultName;

        const Matrix a = readMatrix(it->second);
        const Matrix b = readMatrix(matrixBIt->second);

        Matrix result;
        const RunMetrics metrics =
            runMultiplication(a, b, requestedThreads, requestedCores, &result);
        writeMatrix(resultPath, result);

        std::cout << '\n';
        std::cout << "Processed pair: " << it->second << " x " << matrixBIt->second << '\n';
        printStats(resultPath, metrics);
        ++processed;
    }

    if (processed == 0) {
        throw std::runtime_error("No matching matrix_a/matrix_b pairs were found.");
    }

    std::cout << '\n' << "Total processed pairs: " << processed << '\n';
    return 0;
}

int runBenchmarks(const std::string& inputDirectory,
                  const std::string& outputPath,
                  int requestedThreads,
                  int requestedCores) {
    if (requestedThreads <= 0) {
        throw std::runtime_error("Benchmark mode requires --threads <N>.");
    }
    if (requestedCores <= 0) {
        throw std::runtime_error("Benchmark mode requires --cores <N>.");
    }

    const std::map<std::string, std::string> matricesA =
        collectMatrices(inputDirectory, "matrix_a");
    const std::map<std::string, std::string> matricesB =
        collectMatrices(inputDirectory, "matrix_b");

    if (matricesA.empty() || matricesB.empty()) {
        throw std::runtime_error("No matrix files were found in: " + inputDirectory);
    }

    const std::size_t separator = outputPath.find_last_of("\\/");
    if (separator != std::string::npos) {
        ensureDirectoryExists(outputPath.substr(0, separator));
    }

    const bool fileExists = (_access(outputPath.c_str(), 0) == 0);
    std::ofstream output(outputPath.c_str(), std::ios::app);
    if (!output) {
        throw std::runtime_error("Failed to open benchmark file: " + outputPath);
    }

    if (!fileExists) {
        output << "# size threads cores actual_threads actual_cores time_us operations\n";
    }

    std::cout << "Benchmark mode\n";
    std::cout << "Input directory: " << inputDirectory << '\n';
    std::cout << "Output file: " << outputPath << '\n';
    std::cout << "Requested threads: " << requestedThreads << '\n';
    std::cout << "Requested cores: " << requestedCores << '\n';

    for (std::map<std::string, std::string>::const_iterator it = matricesA.begin();
         it != matricesA.end();
         ++it) {
        const std::string suffix = it->first;
        const std::map<std::string, std::string>::const_iterator matrixBIt =
            matricesB.find(suffix);

        if (matrixBIt == matricesB.end()) {
            continue;
        }

        const Matrix a = readMatrix(it->second);
        const Matrix b = readMatrix(matrixBIt->second);
        const RunMetrics metrics =
            runMultiplication(a, b, requestedThreads, requestedCores, NULL);

        output << metrics.size << ' ' << metrics.requestedThreads << ' '
               << metrics.requestedCores << ' ' << metrics.actualThreads << ' '
               << metrics.actualCores << ' ' << metrics.elapsedMicroseconds << ' '
               << metrics.operationCount << '\n';

        std::cout << '\n';
        std::cout << "Processed pair: " << it->second << " x " << matrixBIt->second << '\n';
        printStats("", metrics);
    }

    return 0;
}

void printUsage(const char* programName) {
    std::cout << "Usage:\n";
    std::cout << "  " << programName
              << " [--threads N] [--cores N] [--input-dir DIR] [--result-dir DIR]\n";
    std::cout << "  " << programName
              << " [--threads N] [--cores N] <matrix_a.txt> <matrix_b.txt> <result.txt>\n";
    std::cout << "  " << programName
              << " --benchmark --threads N --cores N [--input-dir DIR] "
                 "[--benchmark-output FILE]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parseOptions(argc, argv);

        if (options.benchmarkMode) {
            if (!options.positional.empty()) {
                throw std::runtime_error("Benchmark mode does not accept positional files.");
            }
            return runBenchmarks(options.inputDirectory,
                                 options.benchmarkOutputPath,
                                 options.threads,
                                 options.cores);
        }

        if (options.positional.empty()) {
            return processAllPairs(options.inputDirectory,
                                   options.resultDirectory,
                                   options.threads,
                                   options.cores);
        }

        if (options.positional.size() == 3) {
            return processSinglePair(options.positional[0],
                                     options.positional[1],
                                     options.positional[2],
                                     options.threads,
                                     options.cores);
        }

        printUsage(argv[0]);
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        printUsage(argv[0]);
        return 1;
    }
}
