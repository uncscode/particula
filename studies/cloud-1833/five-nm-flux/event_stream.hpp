// Optional, bounded event stream for checking a second threshold classifier.
// All workers share one stdio stream. Each fwrite emits whole event rows.
#pragma once

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <unistd.h>

namespace crossing_replay {
using Row = std::array<double, 4>;

class Stream {
    std::FILE* file;

public:
    Stream(int boxes, int intervals, double cut) {
        const char* descriptor = std::getenv("CLOUD_CROSSING_FD");
        if (descriptor == nullptr) std::abort();
        file = fdopen(dup(std::stoi(descriptor)), "wb");
        if (!file) std::abort();
        const Row header = {1., double(boxes), double(intervals), cut};
        write(&header, 1);
    }

    void write(const Row* rows, size_t count) {
        if (std::fwrite(rows, sizeof(Row), count, file) != count) std::abort();
    }

    ~Stream() {
        if (std::fclose(file) != 0) std::abort();
    }
};

class Batch {
    Stream& stream;
    std::vector<Row> rows;

public:
    explicit Batch(Stream& output) : stream(output) { rows.reserve(8192); }

    void add(int group, double first, double second, double product) {
        rows.push_back({double(group), first, second, product});
        if (rows.size() == 8192) {
            stream.write(rows.data(), rows.size());
            rows.clear();
        }
    }

    ~Batch() { stream.write(rows.data(), rows.size()); }
};
}  // namespace crossing_replay
