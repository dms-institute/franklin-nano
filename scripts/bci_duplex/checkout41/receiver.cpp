// Offline reference receiver. Reads only a digital fixture. No device interface.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <limits>

using Clock = std::chrono::steady_clock;
struct Frame { double value[2], pickup[2]; };
struct Blank { double dark[2], leak[2]; };
struct Config { double a, b, read, bleach, slope, threshold, well; };
struct Result { std::uint32_t row, frame, mask, reserved; std::uint64_t ns; };
constexpr int rows=328, frames=1600, quiet=180, width=16;
static_assert(sizeof(Frame)==32 && sizeof(Blank)==32 && sizeof(Config)==56
              && sizeof(Result)==24 && std::numeric_limits<double>::is_iec559);

struct Receiver {
    Config cfg;
    Blank base;
    double scale[2]{}, ring[2][width]{}, sum[2]{};
    bool armed[2]{true,true};
    int index=0;

    unsigned accept(const Frame& f) {
        const int j=index++;
        double y[2];
        for (int i=0;i<2;++i) {
            if (!std::isfinite(f.value[i]) || f.value[i]>=cfg.well ||
                !std::isfinite(f.pickup[i]) || f.pickup[i]<0 ||
                (j<=quiet && f.pickup[i]>.05))
                throw std::runtime_error("invalid frame");
            y[i]=f.value[i]-base.dark[i]-base.leak[i]*f.pickup[i];
        }
        if (j==0) return 0; // partial exposure
        const double divisor=(cfg.a*cfg.a-cfg.b*cfg.b)*cfg.read;
        const double correction=std::exp(j*cfg.bleach*cfg.read);
        unsigned mask=0;
        for (int i=0;i<2;++i) {
            const double sample=(cfg.a*y[i]-cfg.b*y[1-i])/divisor;
            if (j<=quiet) {
                scale[i]+=sample/quiet;
                if (j==quiet && (!std::isfinite(scale[i]) || std::abs(scale[i]-1)>.1))
                    throw std::runtime_error("invalid preamble");
                continue;
            }
            double& oldest=ring[i][(j-quiet-1)%width];
            sum[i]-=oldest;
            oldest=sample*correction;
            sum[i]+=oldest;
            if (j<quiet+width) continue;
            double v=(sum[i]/width/scale[i]-1)/cfg.slope-.065;
            if (!std::isfinite(v)) throw std::runtime_error("invalid estimate");
            if (v<-.040) armed[i]=true;
            if (v>=cfg.threshold && armed[i]) {
                mask|=1u<<i;
                armed[i]=false;
            }
        }
        return mask;
    }
};

int main(int argc,char** argv) try {
    if (argc!=2) throw std::runtime_error("usage: receiver fixture.bin > timing.bin");
    std::ifstream in(argv[1],std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    std::cout.exceptions(std::ios::badbit|std::ios::failbit);
    Config cfg{};
    in.read(reinterpret_cast<char*>(&cfg),sizeof cfg);
    if (!(cfg.a>cfg.b && cfg.b>=0 && cfg.read>0 && cfg.slope>0 && cfg.well>0 &&
          cfg.bleach>=0 && cfg.threshold>-.040 && std::isfinite(cfg.a+cfg.read+cfg.slope+
          cfg.well+cfg.bleach+cfg.threshold))) throw std::runtime_error("bad config");
    for (unsigned i=0;i<rows;++i) {
        Blank b{};
        Frame data[frames];
        Result result[frames];
        in.read(reinterpret_cast<char*>(&b),sizeof b);
        in.read(reinterpret_cast<char*>(data),sizeof data);
        Receiver rx{cfg,b};
        for (unsigned j=0;j<frames;++j) {
            const auto start=Clock::now();
            const unsigned mask=rx.accept(data[j]);
            const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start);
            result[j]={i,j,mask,0,static_cast<std::uint64_t>(elapsed.count())};
        }
        std::cout.write(reinterpret_cast<char*>(result),sizeof result);
    }
    if (in.peek()!=EOF) throw std::runtime_error("trailing input");
    std::cout.flush();
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
