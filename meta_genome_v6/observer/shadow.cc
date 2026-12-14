#include "observer.h"
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
using namespace mg6;
static_assert(sizeof(int) == 4);
void read_exact(std::istream &file, void *dest, size_t len) {
    if (!file.read(static_cast<char *>(dest), std::streamsize(len)))
        throw std::runtime_error("short read");
}
int main(int argc, char **argv) {
    try {
        int little = 1;
        if (!*reinterpret_cast<Byte *>(&little) || argc != 5)
            throw std::invalid_argument(
                "shadow path/to/v6.i8 seed[0..15] trace.bin output.bin (little endian)");
        std::string label = argv[2];
        if (label.empty() || label.size() > 2 || label.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("bad seed");
        int seed = std::stoi(label);
        if (seed < 0 || seed >= 16)
            throw std::invalid_argument("bad seed");
        DNA bank[16]{};
        std::ifstream genes(argv[1], std::ios::binary);
        read_exact(genes, bank, sizeof bank);
        if (genes.peek() != std::char_traits<char>::eof())
            throw std::invalid_argument("gene length");
        for (const auto &program : bank)
            for (auto value : program.w)
                if (value < -48 || value > 48)
                    throw std::invalid_argument("coefficient out of range");
        shadow::Observer a(bank[seed]);
        std::ifstream in(argv[3], std::ios::binary);
        U header[2]{};
        read_exact(in, header, 8);
        if (header[0] != 0x36474d42u || header[1] > 16384 || header[1] == 0)
            throw std::invalid_argument("bad trace header");
        if (std::ifstream(argv[4]).good())
            throw std::invalid_argument("output exists");
        std::ofstream out(argv[4], std::ios::binary | std::ios::out);
        if (!out.good())
            throw std::runtime_error("cannot open output");
        int actions = 0, births = 0, prunes = 0, looks = 0;
        for (U t = 0; t < header[1]; ++t) {
            int raw[6];
            read_exact(in, raw, sizeof raw);
            if ((raw[0] != 0 && raw[0] != 1))
                throw std::invalid_argument("invalid flags");
            actions += a.decide(raw[0], raw[1], U(raw[2])) != 0;
            a.settle(raw[3], raw[4], raw[5]);
            Byte bytes[sizeof(Tissue)];
            a.snapshot(bytes);
            births += a.event.a[BABY] > 0;
            prunes += a.event.a[RECYCLE] > 0;
            looks += a.event.a[READS] != 0;
            out.write(reinterpret_cast<const char *>(&a.event), sizeof(Frame));
            out.write(reinterpret_cast<const char *>(bytes), sizeof bytes);
        }
        if (in.peek() != std::char_traits<char>::eof())
            throw std::invalid_argument("trailing trace bytes");
        out.close();
        if (!out.good())
            throw std::runtime_error("output write failure");
        std::cout << actions << ' ' << births << ' ' << prunes << ' ' << looks << ' ' << a.mind.money << ' '
                  << a.mind.body << ' ' << a.check.additions << ' ' << a.check.prunings << ' '
                  << a.check.incident << ' ' << a.check.m << ' ' << a.check.delivered << ' '
                  << a.check.cascades << ' ' << a.check.diff << ' ' << a.check.slow << ' '
                  << a.check.background << ' ' << a.check.held << ' ' << a.check.oldpulse << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
