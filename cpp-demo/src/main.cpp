#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fftw3.h>
#include <openvino/openvino.hpp>

namespace fs = std::filesystem;

struct Args {
    std::string model_xml;
    std::string input_wav;
    std::string output_dir = "out-audio";
    std::string device = "CPU";
    std::string performance_hint = "THROUGHPUT";
    std::string num_streams = "AUTO";
    int num_threads = 0;
    int chunk_size = 588800;
    int n_fft = 2048;
    int hop_length = 512;
    int win_length = 2048;
    int num_overlap = 2;   // 2 is faster than 4
    int fftw_threads = 1;
    int workers = 0;       // 0 = auto
    bool normalize = false;
    bool no_progress = false;
    bool hold_console = false;
    bool auto_mode = false;
};

struct AudioData {
    int sample_rate = 0;
    std::vector<float> left;
    std::vector<float> right;
};

struct ChunkBuffers {
    std::vector<std::complex<float>> stft_left;
    std::vector<std::complex<float>> stft_right;
    std::vector<std::complex<float>> mix_fc;
    std::vector<std::complex<float>> sep_fc;
    std::vector<std::complex<float>> spec_left;
    std::vector<std::complex<float>> spec_right;
};

struct NormStats {
    float mean = 0.0f;
    float std = 1.0f;
};

static std::vector<std::string> default_stem_names(size_t num_stems) {
    if (num_stems == 6) {
        return {"bass", "drums", "other", "vocals", "guitar", "piano"};
    }
    std::vector<std::string> names;
    names.reserve(num_stems);
    for (size_t i = 0; i < num_stems; ++i) {
        names.push_back("stem" + std::to_string(i));
    }
    return names;
}

static void print_usage(const char* exe) {
    std::cout
        << "Usage:\n"
        << "  " << exe << " --model_xml <path> --input_wav <path> [options]\n\n"
        << "Double-click mode (no args):\n"
        << "  model_xml = .\\models\\BS-Rofo-SW-Fixed_fp16.xml\n"
        << "  input_wav = .\\test.wav\n"
        << "  output_dir = .\\out-audio\n\n"
        << "Options:\n"
        << "  --output_dir <dir>           Output directory (default: out-audio)\n"
        << "  --device <CPU/GPU/AUTO>      OpenVINO device (default: CPU)\n"
        << "  --performance_hint <mode>    THROUGHPUT or LATENCY (default: THROUGHPUT)\n"
        << "  --num_threads <int>          OpenVINO CPU threads (0 = auto)\n"
        << "  --num_streams <AUTO/int>     OpenVINO streams (default: AUTO)\n"
        << "  --chunk_size <int>           Audio chunk size (default: 588800)\n"
        << "  --n_fft <int>                STFT n_fft (default: 2048)\n"
        << "  --hop_length <int>           STFT hop length (default: 512)\n"
        << "  --win_length <int>           STFT window length (default: 2048)\n"
        << "  --num_overlap <int>          Overlap chunks (default: 2)\n"
        << "  --fftw_threads <int>         FFTW threads (default: 1)\n"
        << "  --workers <int>              Parallel chunk workers (0 = auto)\n"
        << "  --hold_console               Wait for Enter before exit\n"
        << "  --normalize                  Enable mean/std normalization\n"
        << "  --no_progress                Disable progress prints\n";
}

static Args parse_args(int argc, char** argv) {
    Args args;
    if (argc == 1) {
        args.model_xml = "models/BS-Rofo-SW-Fixed_fp16.xml";
        args.input_wav = "test.wav";
        args.output_dir = "out-audio";
        args.hold_console = true;
        args.auto_mode = true;
        return args;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto need_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for argument: " + name);
            }
            return argv[++i];
        };

        if (key == "--model_xml") args.model_xml = need_value(key);
        else if (key == "--input_wav") args.input_wav = need_value(key);
        else if (key == "--output_dir") args.output_dir = need_value(key);
        else if (key == "--device") args.device = need_value(key);
        else if (key == "--performance_hint") args.performance_hint = need_value(key);
        else if (key == "--num_threads") args.num_threads = std::stoi(need_value(key));
        else if (key == "--num_streams") args.num_streams = need_value(key);
        else if (key == "--chunk_size") args.chunk_size = std::stoi(need_value(key));
        else if (key == "--n_fft") args.n_fft = std::stoi(need_value(key));
        else if (key == "--hop_length") args.hop_length = std::stoi(need_value(key));
        else if (key == "--win_length") args.win_length = std::stoi(need_value(key));
        else if (key == "--num_overlap") args.num_overlap = std::stoi(need_value(key));
        else if (key == "--fftw_threads") args.fftw_threads = std::stoi(need_value(key));
        else if (key == "--workers") args.workers = std::stoi(need_value(key));
        else if (key == "--hold_console") args.hold_console = true;
        else if (key == "--normalize") args.normalize = true;
        else if (key == "--no_progress") args.no_progress = true;
        else if (key == "--help" || key == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + key);
        }
    }

    if (args.model_xml.empty() || args.input_wav.empty()) {
        throw std::runtime_error("Both --model_xml and --input_wav are required.");
    }
    if (args.chunk_size <= 0 || args.n_fft <= 0 || args.hop_length <= 0 || args.win_length <= 0) {
        throw std::runtime_error("chunk_size/n_fft/hop_length/win_length must be positive.");
    }
    if (args.num_overlap <= 0) {
        throw std::runtime_error("num_overlap must be positive.");
    }
    if (args.fftw_threads <= 0) {
        throw std::runtime_error("fftw_threads must be positive.");
    }
    if (args.workers < 0) {
        throw std::runtime_error("workers must be >= 0.");
    }
    return args;
}

static std::string format_local_time(std::time_t t) {
    std::tm tm_buf{};
    localtime_s(&tm_buf, &t);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

static void wait_for_enter_to_exit() {
    std::cout << "Press Enter to exit...";
    std::cout.flush();
    std::string line;
    std::getline(std::cin, line);
}

template <typename T>
static T read_le(std::ifstream& f) {
    T value{};
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!f) {
        throw std::runtime_error("Failed to read from WAV file.");
    }
    return value;
}

static float decode_sample(const uint8_t* ptr, uint16_t audio_format, uint16_t bits_per_sample) {
    if (audio_format == 1) {  // PCM int
        if (bits_per_sample == 16) {
            int16_t v;
            std::memcpy(&v, ptr, sizeof(int16_t));
            return static_cast<float>(v) / 32768.0f;
        }
        if (bits_per_sample == 24) {
            int32_t v = (static_cast<int32_t>(ptr[0]) |
                        (static_cast<int32_t>(ptr[1]) << 8) |
                        (static_cast<int32_t>(ptr[2]) << 16));
            if (v & 0x800000) v |= ~0xFFFFFF;
            return static_cast<float>(v) / 8388608.0f;
        }
        if (bits_per_sample == 32) {
            int32_t v;
            std::memcpy(&v, ptr, sizeof(int32_t));
            return static_cast<float>(v) / 2147483648.0f;
        }
    } else if (audio_format == 3) {  // IEEE float
        if (bits_per_sample == 32) {
            float v;
            std::memcpy(&v, ptr, sizeof(float));
            return v;
        }
    }
    throw std::runtime_error("Unsupported WAV format. Support: PCM16/24/32 or Float32.");
}

static AudioData load_wav_stereo(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open WAV file: " + path);
    }

    char riff[4];
    f.read(riff, 4);
    if (std::strncmp(riff, "RIFF", 4) != 0) {
        throw std::runtime_error("Invalid WAV: missing RIFF");
    }
    (void)read_le<uint32_t>(f);  // riff size
    char wave[4];
    f.read(wave, 4);
    if (std::strncmp(wave, "WAVE", 4) != 0) {
        throw std::runtime_error("Invalid WAV: missing WAVE");
    }

    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    std::vector<uint8_t> audio_bytes;

    while (f && !f.eof()) {
        char chunk_id[4];
        f.read(chunk_id, 4);
        if (!f) break;
        uint32_t chunk_size = read_le<uint32_t>(f);

        if (std::strncmp(chunk_id, "fmt ", 4) == 0) {
            if (chunk_size < 16) {
                throw std::runtime_error("Invalid WAV fmt chunk.");
            }
            audio_format = read_le<uint16_t>(f);
            num_channels = read_le<uint16_t>(f);
            sample_rate = read_le<uint32_t>(f);
            (void)read_le<uint32_t>(f);  // byte rate
            (void)read_le<uint16_t>(f);  // block align
            bits_per_sample = read_le<uint16_t>(f);

            const uint32_t remain = chunk_size - 16;
            if (remain > 0) f.seekg(remain, std::ios::cur);
        } else if (std::strncmp(chunk_id, "data", 4) == 0) {
            audio_bytes.resize(chunk_size);
            f.read(reinterpret_cast<char*>(audio_bytes.data()), static_cast<std::streamsize>(chunk_size));
        } else {
            f.seekg(chunk_size, std::ios::cur);
        }

        if (chunk_size & 1U) {
            f.seekg(1, std::ios::cur);
        }
    }

    if (audio_bytes.empty()) {
        throw std::runtime_error("Invalid WAV: data chunk not found.");
    }
    if (num_channels == 0 || sample_rate == 0 || bits_per_sample == 0) {
        throw std::runtime_error("Invalid WAV: fmt chunk not parsed.");
    }

    const int bytes_per_sample = bits_per_sample / 8;
    const size_t frame_count = audio_bytes.size() / (static_cast<size_t>(bytes_per_sample) * num_channels);
    if (frame_count == 0) {
        throw std::runtime_error("WAV contains no audio frames.");
    }

    AudioData out;
    out.sample_rate = static_cast<int>(sample_rate);
    out.left.resize(frame_count);
    out.right.resize(frame_count);

    const uint8_t* p = audio_bytes.data();
    for (size_t i = 0; i < frame_count; ++i) {
        float ch0 = 0.0f;
        float ch1 = 0.0f;
        for (uint16_t ch = 0; ch < num_channels; ++ch) {
            float v = decode_sample(p, audio_format, bits_per_sample);
            p += bytes_per_sample;
            if (ch == 0) ch0 = v;
            if (ch == 1) ch1 = v;
        }

        if (num_channels == 1) ch1 = ch0;
        out.left[i] = ch0;
        out.right[i] = (num_channels >= 2) ? ch1 : ch0;
    }

    return out;
}

static void write_wav_pcm16(const std::string& path, const std::vector<float>& left, const std::vector<float>& right, int sample_rate) {
    if (left.size() != right.size()) {
        throw std::runtime_error("write_wav_pcm16: channel length mismatch.");
    }

    const uint16_t channels = 2;
    const uint16_t bits = 16;
    const uint16_t block_align = channels * (bits / 8);
    const uint32_t byte_rate = static_cast<uint32_t>(sample_rate) * block_align;
    const uint32_t data_size = static_cast<uint32_t>(left.size() * block_align);
    const uint32_t riff_size = 4 + 8 + 16 + 8 + data_size;

    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open output WAV: " + path);
    }

    auto write_u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };

    f.write("RIFF", 4);
    write_u32(riff_size);
    f.write("WAVE", 4);

    f.write("fmt ", 4);
    write_u32(16);
    write_u16(1);  // PCM
    write_u16(channels);
    write_u32(static_cast<uint32_t>(sample_rate));
    write_u32(byte_rate);
    write_u16(block_align);
    write_u16(bits);

    f.write("data", 4);
    write_u32(data_size);

    for (size_t i = 0; i < left.size(); ++i) {
        float l = std::max(-1.0f, std::min(1.0f, left[i]));
        float r = std::max(-1.0f, std::min(1.0f, right[i]));
        int16_t li = static_cast<int16_t>(std::lrint(l * 32767.0f));
        int16_t ri = static_cast<int16_t>(std::lrint(r * 32767.0f));
        f.write(reinterpret_cast<const char*>(&li), sizeof(li));
        f.write(reinterpret_cast<const char*>(&ri), sizeof(ri));
    }
}

static int reflect_index(int idx, int length) {
    if (length <= 1) return 0;
    while (idx < 0 || idx >= length) {
        if (idx < 0) idx = -idx;
        if (idx >= length) idx = 2 * length - 2 - idx;
    }
    return idx;
}

static std::vector<float> reflect_pad(const std::vector<float>& x, int left, int right) {
    const int n = static_cast<int>(x.size());
    std::vector<float> out(left + n + right, 0.0f);
    for (int i = 0; i < static_cast<int>(out.size()); ++i) {
        int src = i - left;
        src = reflect_index(src, n);
        out[i] = x[src];
    }
    return out;
}

static std::vector<float> right_pad_segment(const std::vector<float>& x, int target_len, bool reflect_mode) {
    if (static_cast<int>(x.size()) >= target_len) return x;

    const int src_len = static_cast<int>(x.size());
    std::vector<float> out(target_len, 0.0f);
    std::copy(x.begin(), x.end(), out.begin());

    if (reflect_mode && src_len > 1) {
        for (int i = src_len; i < target_len; ++i) {
            const int src = reflect_index(i, src_len);
            out[i] = x[src];
        }
    }
    return out;
}

static void fill_chunk_with_padding(
    const std::vector<float>& src,
    size_t start,
    size_t seg_len,
    int chunk_size,
    std::vector<float>& out
) {
    if (out.size() != static_cast<size_t>(chunk_size)) {
        out.resize(static_cast<size_t>(chunk_size));
    }
    if (seg_len > static_cast<size_t>(chunk_size)) {
        throw std::runtime_error("fill_chunk_with_padding: seg_len > chunk_size");
    }
    std::copy_n(src.data() + static_cast<std::ptrdiff_t>(start), seg_len, out.data());

    if (seg_len == static_cast<size_t>(chunk_size)) return;

    const bool reflect_mode = seg_len > static_cast<size_t>(chunk_size / 2);
    if (reflect_mode && seg_len > 1) {
        const int valid = static_cast<int>(seg_len);
        for (int i = valid; i < chunk_size; ++i) {
            const int idx = reflect_index(i, valid);
            out[static_cast<size_t>(i)] = out[static_cast<size_t>(idx)];
        }
    } else {
        std::fill(out.begin() + static_cast<std::ptrdiff_t>(seg_len), out.end(), 0.0f);
    }
}

static std::vector<float> build_hann_window_periodic(int win_length) {
    constexpr float kPi = 3.14159265358979323846f;
    std::vector<float> w(win_length, 0.0f);
    for (int i = 0; i < win_length; ++i) {
        w[i] = 0.5f - 0.5f * std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(win_length));
    }
    return w;
}

class StftIStftFftw {
public:
    StftIStftFftw(int n_fft, int hop, int win_length, int fftw_threads)
        : n_fft_(n_fft), hop_(hop), win_length_(win_length), pad_(n_fft / 2), freq_bins_(n_fft / 2 + 1) {
        if (win_length_ != n_fft_) {
            throw std::runtime_error("This demo expects win_length == n_fft.");
        }

        window_ = build_hann_window_periodic(win_length_);
        window_sq_.resize(win_length_);
        for (int i = 0; i < win_length_; ++i) {
            window_sq_[i] = window_[i] * window_[i];
        }

        fft_in_ = static_cast<float*>(fftwf_malloc(sizeof(float) * n_fft_));
        fft_out_ = static_cast<fftwf_complex*>(fftwf_malloc(sizeof(fftwf_complex) * freq_bins_));
        ifft_in_ = static_cast<fftwf_complex*>(fftwf_malloc(sizeof(fftwf_complex) * freq_bins_));
        ifft_out_ = static_cast<float*>(fftwf_malloc(sizeof(float) * n_fft_));
        if (!fft_in_ || !fft_out_ || !ifft_in_ || !ifft_out_) {
            throw std::runtime_error("Failed to allocate FFTW buffers.");
        }

        {
            static std::mutex fftw_plan_mutex;
            std::lock_guard<std::mutex> lock(fftw_plan_mutex);

            if (fftw_threads > 1) {
                if (fftwf_init_threads() == 0) {
                    throw std::runtime_error("fftwf_init_threads() failed.");
                }
                fftwf_plan_with_nthreads(fftw_threads);
                uses_threads_ = true;
            }

            fft_plan_ = fftwf_plan_dft_r2c_1d(n_fft_, fft_in_, fft_out_, FFTW_MEASURE);
            ifft_plan_ = fftwf_plan_dft_c2r_1d(n_fft_, ifft_in_, ifft_out_, FFTW_MEASURE);
        }
        if (!fft_plan_ || !ifft_plan_) {
            throw std::runtime_error("Failed to create FFTW plans.");
        }
    }

    ~StftIStftFftw() {
        if (fft_plan_) fftwf_destroy_plan(fft_plan_);
        if (ifft_plan_) fftwf_destroy_plan(ifft_plan_);
        if (fft_in_) fftwf_free(fft_in_);
        if (fft_out_) fftwf_free(fft_out_);
        if (ifft_in_) fftwf_free(ifft_in_);
        if (ifft_out_) fftwf_free(ifft_out_);
    }

    int frame_count(int signal_len) const {
        const int padded_len = signal_len + 2 * pad_;
        return (padded_len - n_fft_) / hop_ + 1;
    }

    int freq_bins() const { return freq_bins_; }

    void stft(const std::vector<float>& signal, std::vector<std::complex<float>>& spec, int expected_frames) {
        std::vector<float> padded = reflect_pad(signal, pad_, pad_);
        const int frames = (static_cast<int>(padded.size()) - n_fft_) / hop_ + 1;
        if (frames != expected_frames) {
            throw std::runtime_error("STFT frame count mismatch.");
        }

        spec.assign(static_cast<size_t>(freq_bins_) * frames, {0.0f, 0.0f});

        for (int t = 0; t < frames; ++t) {
            const int offset = t * hop_;
            for (int i = 0; i < n_fft_; ++i) {
                fft_in_[i] = padded[offset + i] * window_[i];
            }
            fftwf_execute(fft_plan_);

            for (int f = 0; f < freq_bins_; ++f) {
                spec[static_cast<size_t>(f) * frames + t] = {fft_out_[f][0], fft_out_[f][1]};
            }
        }
    }

    std::vector<float> istft(const std::vector<std::complex<float>>& spec, int frames, int output_length) {
        const int padded_len = output_length + 2 * pad_;
        std::vector<float> y(static_cast<size_t>(padded_len), 0.0f);
        std::vector<float> wsum(static_cast<size_t>(padded_len), 0.0f);

        for (int t = 0; t < frames; ++t) {
            for (int f = 0; f < freq_bins_; ++f) {
                const auto c = spec[static_cast<size_t>(f) * frames + t];
                ifft_in_[f][0] = c.real();
                ifft_in_[f][1] = c.imag();
            }
            fftwf_execute(ifft_plan_);

            const int offset = t * hop_;
            for (int i = 0; i < n_fft_; ++i) {
                const float v = (ifft_out_[i] / static_cast<float>(n_fft_)) * window_[i];
                y[offset + i] += v;
                wsum[offset + i] += window_sq_[i];
            }
        }

        for (int i = 0; i < padded_len; ++i) {
            if (wsum[i] > 1e-8f) y[i] /= wsum[i];
        }

        std::vector<float> out(static_cast<size_t>(output_length), 0.0f);
        std::copy(y.begin() + pad_, y.begin() + pad_ + output_length, out.begin());
        return out;
    }

private:
    int n_fft_ = 0;
    int hop_ = 0;
    int win_length_ = 0;
    int pad_ = 0;
    int freq_bins_ = 0;
    bool uses_threads_ = false;

    std::vector<float> window_;
    std::vector<float> window_sq_;

    float* fft_in_ = nullptr;
    fftwf_complex* fft_out_ = nullptr;
    fftwf_plan fft_plan_ = nullptr;

    fftwf_complex* ifft_in_ = nullptr;
    float* ifft_out_ = nullptr;
    fftwf_plan ifft_plan_ = nullptr;
};

static NormStats normalize_audio(std::vector<float>& left, std::vector<float>& right) {
    if (left.size() != right.size()) throw std::runtime_error("normalize_audio: length mismatch");

    const size_t n = left.size();
    if (n == 0) return {};

    double mean = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mean += 0.5 * (static_cast<double>(left[i]) + static_cast<double>(right[i]));
    }
    mean /= static_cast<double>(n);

    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double m = 0.5 * (static_cast<double>(left[i]) + static_cast<double>(right[i]));
        const double d = m - mean;
        var += d * d;
    }
    var /= static_cast<double>(n);
    double std = std::sqrt(std::max(var, 1e-16));

    const float m = static_cast<float>(mean);
    const float s = static_cast<float>(std);
    for (size_t i = 0; i < n; ++i) {
        left[i] = (left[i] - m) / s;
        right[i] = (right[i] - m) / s;
    }

    return {m, s};
}

static void denormalize_audio(std::vector<float>& left, std::vector<float>& right, const NormStats& stats) {
    for (size_t i = 0; i < left.size(); ++i) {
        left[i] = left[i] * stats.std + stats.mean;
        right[i] = right[i] * stats.std + stats.mean;
    }
}

static std::vector<float> build_overlap_window(int chunk_size, int fade_size) {
    std::vector<float> window(chunk_size, 1.0f);
    if (fade_size <= 1) return window;

    for (int i = 0; i < fade_size; ++i) {
        window[i] = static_cast<float>(i) / static_cast<float>(fade_size - 1);
        window[chunk_size - fade_size + i] = static_cast<float>(fade_size - 1 - i) / static_cast<float>(fade_size - 1);
    }
    return window;
}

static void prepare_multistem_input(
    StftIStftFftw& stft,
    ov::Tensor& input_tensor,
    ChunkBuffers& buf,
    const std::vector<float>& part_left,
    const std::vector<float>& part_right,
    int frames
) {
    stft.stft(part_left, buf.stft_left, frames);
    stft.stft(part_right, buf.stft_right, frames);

    const int freq_bins = stft.freq_bins();
    const int freq_channels = freq_bins * 2;
    const size_t fc_size = static_cast<size_t>(freq_channels) * frames;
    if (buf.mix_fc.size() != fc_size) buf.mix_fc.resize(fc_size);
    if (buf.sep_fc.size() != fc_size) buf.sep_fc.resize(fc_size);
    if (buf.spec_left.size() != static_cast<size_t>(freq_bins) * frames) {
        buf.spec_left.resize(static_cast<size_t>(freq_bins) * frames);
    }
    if (buf.spec_right.size() != static_cast<size_t>(freq_bins) * frames) {
        buf.spec_right.resize(static_cast<size_t>(freq_bins) * frames);
    }

    float* input_ptr = input_tensor.data<float>();
    for (int t = 0; t < frames; ++t) {
        for (int f = 0; f < freq_bins; ++f) {
            const int fc0 = f * 2;
            const int fc1 = fc0 + 1;

            const auto c0 = buf.stft_left[static_cast<size_t>(f) * frames + t];
            const auto c1 = buf.stft_right[static_cast<size_t>(f) * frames + t];

            buf.mix_fc[static_cast<size_t>(fc0) * frames + t] = c0;
            buf.mix_fc[static_cast<size_t>(fc1) * frames + t] = c1;

            const size_t base0 = (static_cast<size_t>(t) * freq_channels + fc0) * 2;
            const size_t base1 = (static_cast<size_t>(t) * freq_channels + fc1) * 2;

            input_ptr[base0] = c0.real();
            input_ptr[base0 + 1] = c0.imag();
            input_ptr[base1] = c1.real();
            input_ptr[base1 + 1] = c1.imag();
        }
    }
}

template <typename StemCallback>
static void postprocess_multistem_output(
    StftIStftFftw& stft,
    ov::InferRequest& infer_request,
    ChunkBuffers& buf,
    const std::vector<float>& part_left,
    const std::vector<float>& part_right,
    int frames,
    int num_stems,
    StemCallback&& on_stem_ready
) {
    const int freq_bins = stft.freq_bins();
    const int freq_channels = freq_bins * 2;

    const ov::Tensor output_tensor = infer_request.get_output_tensor(0);
    const float* mask_ptr = output_tensor.data<const float>();

    for (int stem = 0; stem < num_stems; ++stem) {
        for (int fc = 0; fc < freq_channels; ++fc) {
            for (int t = 0; t < frames; ++t) {
                const size_t idx = ((((static_cast<size_t>(stem) * freq_channels) + static_cast<size_t>(fc))
                                    * static_cast<size_t>(frames)) + static_cast<size_t>(t)) * 2;
                const std::complex<float> mask(mask_ptr[idx], mask_ptr[idx + 1]);
                buf.sep_fc[static_cast<size_t>(fc) * frames + t] =
                    buf.mix_fc[static_cast<size_t>(fc) * frames + t] * mask;
            }
        }

        for (int f = 0; f < freq_bins; ++f) {
            for (int t = 0; t < frames; ++t) {
                buf.spec_left[static_cast<size_t>(f) * frames + t] =
                    buf.sep_fc[static_cast<size_t>(f * 2) * frames + t];
                buf.spec_right[static_cast<size_t>(f) * frames + t] =
                    buf.sep_fc[static_cast<size_t>(f * 2 + 1) * frames + t];
            }
        }

        std::vector<float> stem_left = stft.istft(buf.spec_left, frames, static_cast<int>(part_left.size()));
        std::vector<float> stem_right = stft.istft(buf.spec_right, frames, static_cast<int>(part_right.size()));
        on_stem_ready(stem, stem_left, stem_right);
    }
}

int main(int argc, char** argv) {
    bool hold_console = false;
    std::time_t wall_start = std::time(nullptr);
    try {
        const Args args = parse_args(argc, argv);
        hold_console = args.hold_console;
        wall_start = std::time(nullptr);

        std::cout << "Start time: " << format_local_time(wall_start) << "\n";
        if (args.auto_mode) {
            std::cout << "Auto mode: model_xml=.\\" << args.model_xml
                      << ", input_wav=.\\" << args.input_wav
                      << ", output_dir=.\\" << args.output_dir << "\n";
        }

        const auto t0 = std::chrono::high_resolution_clock::now();

        if (!fs::exists(args.model_xml)) {
            throw std::runtime_error("Model XML not found: " + args.model_xml);
        }
        if (!fs::exists(args.input_wav)) {
            throw std::runtime_error("Input WAV not found: " + args.input_wav);
        }

        AudioData audio = load_wav_stereo(args.input_wav);
        std::vector<float> mix_orig_left = audio.left;
        std::vector<float> mix_orig_right = audio.right;

        NormStats stats{};
        if (args.normalize) {
            stats = normalize_audio(audio.left, audio.right);
            std::cout << "Normalization enabled: mean=" << stats.mean << ", std=" << stats.std << "\n";
        }

        const int step = args.chunk_size / args.num_overlap;
        if (step <= 0) {
            throw std::runtime_error("Invalid step. Check chunk_size and num_overlap.");
        }
        const int fade_size = args.chunk_size / 10;
        const int border = args.chunk_size - step;

        std::vector<float> mix_work_left = audio.left;
        std::vector<float> mix_work_right = audio.right;
        bool border_padded = false;
        if (static_cast<int>(audio.left.size()) > 2 * border && border > 0) {
            mix_work_left = reflect_pad(audio.left, border, border);
            mix_work_right = reflect_pad(audio.right, border, border);
            border_padded = true;
        }

        const size_t mix_work_len = mix_work_left.size();
        std::vector<float> counter(mix_work_len, 0.0f);
        const std::vector<float> ola_window = build_overlap_window(args.chunk_size, fade_size);
        const size_t chunk_total = (mix_work_len + step - 1) / step;

        struct ChunkTask {
            size_t start = 0;
            size_t seg_len = 0;
            bool first = false;
            bool last = false;
        };
        std::vector<ChunkTask> tasks;
        tasks.reserve(chunk_total);
        for (size_t start = 0; start < mix_work_len; start += static_cast<size_t>(step)) {
            const size_t remain = mix_work_len - start;
            const size_t seg_len = std::min(static_cast<size_t>(args.chunk_size), remain);
            tasks.push_back(ChunkTask{
                start,
                seg_len,
                start == 0,
                start + static_cast<size_t>(step) >= mix_work_len
            });
        }

        const unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
        size_t worker_count = 1;
        if (args.workers > 0) {
            worker_count = static_cast<size_t>(args.workers);
        } else {
            worker_count = std::max<size_t>(1, hw / 2);
        }
        worker_count = std::min(worker_count, tasks.size());
        if (worker_count == 0) worker_count = 1;

        ov::Core core;

        ov::AnyMap ov_config;
        ov_config["PERFORMANCE_HINT"] = args.performance_hint;
        ov_config["ENABLE_CPU_PINNING"] = "YES";
        if (args.num_threads > 0) ov_config["INFERENCE_NUM_THREADS"] = args.num_threads;
        if (!args.num_streams.empty()) {
            // Keep OpenVINO AUTO scheduling untouched when user passes AUTO.
            ov_config["NUM_STREAMS"] = args.num_streams;
        }

        auto t_compile_start = std::chrono::high_resolution_clock::now();
        ov::CompiledModel compiled = core.compile_model(args.model_xml, args.device, ov_config);
        auto t_compile_end = std::chrono::high_resolution_clock::now();

        const ov::Shape model_input_shape = compiled.input().get_shape();   // [1, T, 4100]
        const ov::Shape model_output_shape = compiled.output(0).get_shape(); // [1, S, 2050, T, 2]
        if (model_input_shape.size() != 3) {
            throw std::runtime_error("Expected model input rank=3 [B,T,F], got rank=" +
                                     std::to_string(model_input_shape.size()));
        }
        if (model_output_shape.size() != 5) {
            throw std::runtime_error("Expected model output rank=5 [B,S,F,T,2], got rank=" +
                                     std::to_string(model_output_shape.size()));
        }

        const int model_num_stems = static_cast<int>(model_output_shape[1]);
        const int model_freq_channels = static_cast<int>(model_output_shape[2]);
        const int model_frames = static_cast<int>(model_output_shape[3]);
        const int model_complex_dim = static_cast<int>(model_output_shape[4]);
        if (model_num_stems <= 0) {
            throw std::runtime_error("Invalid model stem count from output shape.");
        }
        if (model_complex_dim != 2) {
            throw std::runtime_error("Expected last output dim=2 (real/imag), got " +
                                     std::to_string(model_complex_dim));
        }

        const int pad = args.n_fft / 2;
        const int frames = (args.chunk_size + 2 * pad - args.n_fft) / args.hop_length + 1;
        const int freq_channels = (args.n_fft / 2 + 1) * 2;
        if (frames <= 0) {
            throw std::runtime_error("Invalid STFT frame count. Check chunk_size/n_fft/hop_length.");
        }
        if (model_input_shape[2] != static_cast<size_t>(freq_channels * 2)) {
            throw std::runtime_error(
                "Model input feature mismatch. Expected " + std::to_string(freq_channels * 2) +
                ", model has " + std::to_string(model_input_shape[2]) +
                ". Check n_fft/channels or model file."
            );
        }
        if (model_input_shape[1] != static_cast<size_t>(frames) || model_frames != frames) {
            throw std::runtime_error(
                "Frame count mismatch between model and STFT pipeline. model_input_T=" +
                std::to_string(model_input_shape[1]) + ", model_output_T=" + std::to_string(model_frames) +
                ", computed_T=" + std::to_string(frames) + ". Check chunk_size/hop_length."
            );
        }
        if (model_freq_channels != freq_channels) {
            throw std::runtime_error(
                "Frequency-channel mismatch. model_output_F=" + std::to_string(model_freq_channels) +
                ", computed_F=" + std::to_string(freq_channels) + "."
            );
        }

        std::vector<std::string> stem_names = default_stem_names(static_cast<size_t>(model_num_stems));
        std::vector<std::vector<float>> result_left(
            static_cast<size_t>(model_num_stems), std::vector<float>(mix_work_len, 0.0f)
        );
        std::vector<std::vector<float>> result_right(
            static_cast<size_t>(model_num_stems), std::vector<float>(mix_work_len, 0.0f)
        );

        std::cout << "Device: " << args.device
                  << ", hint=" << args.performance_hint
                  << ", ov_threads=" << args.num_threads
                  << ", streams=" << args.num_streams
                  << ", workers=" << worker_count
                  << ", fftw_threads=" << args.fftw_threads
                  << ", stems=" << model_num_stems
                  << ", overlap=" << args.num_overlap
                  << ", frames=" << frames << "\n";
        std::cout << "Compile time: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(t_compile_end - t_compile_start).count()
                  << " ms\n";

        auto t_infer_start = std::chrono::high_resolution_clock::now();
        std::vector<std::vector<size_t>> phase_task_indices(static_cast<size_t>(args.num_overlap));
        for (size_t i = 0; i < tasks.size(); ++i) {
            phase_task_indices[i % static_cast<size_t>(args.num_overlap)].push_back(i);
        }

        std::atomic<size_t> done_count{0};
        std::atomic<bool> stop_flag{false};
        std::mutex print_mutex;
        std::mutex err_mutex;
        std::exception_ptr worker_error = nullptr;
        const size_t progress_step = std::max<size_t>(1, chunk_total / 20);

        for (int phase = 0; phase < args.num_overlap; ++phase) {
            if (stop_flag.load(std::memory_order_relaxed)) break;
            const std::vector<size_t>& phase_indices = phase_task_indices[static_cast<size_t>(phase)];
            if (phase_indices.empty()) continue;

            std::atomic<size_t> phase_next{0};
            const size_t phase_workers = std::max<size_t>(1, std::min(worker_count, phase_indices.size()));
            std::vector<std::thread> phase_threads;
            phase_threads.reserve(phase_workers);

            auto phase_worker_fn = [&]() {
                try {
                    StftIStftFftw stft_local(args.n_fft, args.hop_length, args.win_length, args.fftw_threads);
                    struct AsyncSlot {
                        ov::InferRequest infer_request;
                        ov::Tensor input_tensor;
                        ChunkBuffers buffers;
                        std::vector<float> part_left;
                        std::vector<float> part_right;
                        std::vector<float> chunk_weights;
                        size_t task_start = 0;
                        size_t task_seg_len = 0;
                        bool active = false;
                    };

                    std::vector<AsyncSlot> slots;
                    slots.reserve(2);
                    for (int i = 0; i < 2; ++i) {
                        AsyncSlot slot;
                        slot.infer_request = compiled.create_infer_request();
                        slot.input_tensor = ov::Tensor(
                            ov::element::f32,
                            {1, static_cast<size_t>(frames), static_cast<size_t>(freq_channels * 2)}
                        );
                        slot.infer_request.set_input_tensor(slot.input_tensor);
                        slot.part_left.resize(static_cast<size_t>(args.chunk_size), 0.0f);
                        slot.part_right.resize(static_cast<size_t>(args.chunk_size), 0.0f);
                        slot.chunk_weights.resize(static_cast<size_t>(args.chunk_size), 1.0f);
                        slots.push_back(std::move(slot));
                    }

                    auto launch_one = [&](AsyncSlot& slot) -> bool {
                        const size_t local_idx = phase_next.fetch_add(1);
                        if (local_idx >= phase_indices.size()) return false;

                        const ChunkTask& task = tasks[phase_indices[local_idx]];
                        fill_chunk_with_padding(
                            mix_work_left, task.start, task.seg_len, args.chunk_size, slot.part_left
                        );
                        fill_chunk_with_padding(
                            mix_work_right, task.start, task.seg_len, args.chunk_size, slot.part_right
                        );

                        for (size_t i = 0; i < task.seg_len; ++i) {
                            float w = ola_window[i];
                            if (task.first && i < static_cast<size_t>(fade_size)) w = 1.0f;
                            if (task.last && i >= static_cast<size_t>(args.chunk_size - fade_size)) w = 1.0f;
                            slot.chunk_weights[i] = w;
                            counter[task.start + i] += w;
                        }

                        prepare_multistem_input(
                            stft_local,
                            slot.input_tensor,
                            slot.buffers,
                            slot.part_left,
                            slot.part_right,
                            frames
                        );
                        slot.task_start = task.start;
                        slot.task_seg_len = task.seg_len;
                        slot.active = true;
                        slot.infer_request.start_async();
                        return true;
                    };

                    auto finalize_one = [&](AsyncSlot& slot) {
                        if (!slot.active) return;
                        slot.infer_request.wait();

                        postprocess_multistem_output(
                            stft_local,
                            slot.infer_request,
                            slot.buffers,
                            slot.part_left,
                            slot.part_right,
                            frames,
                            model_num_stems,
                            [&](int stem_id, const std::vector<float>& stem_left, const std::vector<float>& stem_right) {
                                const size_t sid = static_cast<size_t>(stem_id);
                                auto& dst_left = result_left[sid];
                                auto& dst_right = result_right[sid];
                                for (size_t i = 0; i < slot.task_seg_len; ++i) {
                                    const float w = slot.chunk_weights[i];
                                    dst_left[slot.task_start + i] += stem_left[i] * w;
                                    dst_right[slot.task_start + i] += stem_right[i] * w;
                                }
                            }
                        );

                        slot.active = false;
                        const size_t done = done_count.fetch_add(1) + 1;
                        if (!args.no_progress && (done % progress_step == 0 || done == chunk_total)) {
                            std::lock_guard<std::mutex> lock(print_mutex);
                            std::cout << "Progress: " << done << "/" << chunk_total << " chunks\r" << std::flush;
                        }
                    };

                    for (auto& slot : slots) {
                        if (!launch_one(slot)) break;
                    }

                    while (!stop_flag.load(std::memory_order_relaxed)) {
                        bool launched = false;
                        for (auto& slot : slots) {
                            if (!slot.active) {
                                if (launch_one(slot)) {
                                    launched = true;
                                }
                            }
                        }
                        if (launched) {
                            continue;
                        }

                        bool drained = false;
                        for (auto& slot : slots) {
                            if (slot.active) {
                                finalize_one(slot);
                                drained = true;
                                break;
                            }
                        }
                        if (!drained) {
                            break;
                        }
                    }

                    for (auto& slot : slots) {
                        if (slot.active) {
                            finalize_one(slot);
                        }
                    }
                } catch (...) {
                    stop_flag.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(err_mutex);
                    if (!worker_error) worker_error = std::current_exception();
                }
            };

            for (size_t i = 0; i < phase_workers; ++i) {
                phase_threads.emplace_back(phase_worker_fn);
            }
            for (auto& th : phase_threads) {
                th.join();
            }
            if (worker_error) std::rethrow_exception(worker_error);
        }

        if (worker_error) std::rethrow_exception(worker_error);
        if (!args.no_progress) std::cout << "\n";
        auto t_infer_end = std::chrono::high_resolution_clock::now();

        std::vector<std::vector<float>> stems_out_left(
            static_cast<size_t>(model_num_stems), std::vector<float>(mix_work_len, 0.0f)
        );
        std::vector<std::vector<float>> stems_out_right(
            static_cast<size_t>(model_num_stems), std::vector<float>(mix_work_len, 0.0f)
        );
        for (int stem_id = 0; stem_id < model_num_stems; ++stem_id) {
            for (size_t i = 0; i < mix_work_len; ++i) {
                const float c = std::max(counter[i], 1e-8f);
                stems_out_left[static_cast<size_t>(stem_id)][i] =
                    result_left[static_cast<size_t>(stem_id)][i] / c;
                stems_out_right[static_cast<size_t>(stem_id)][i] =
                    result_right[static_cast<size_t>(stem_id)][i] / c;
            }
        }

        if (border_padded) {
            const std::ptrdiff_t dst_len = static_cast<std::ptrdiff_t>(mix_orig_left.size());
            for (int stem_id = 0; stem_id < model_num_stems; ++stem_id) {
                auto& left = stems_out_left[static_cast<size_t>(stem_id)];
                auto& right = stems_out_right[static_cast<size_t>(stem_id)];
                left = std::vector<float>(left.begin() + border, left.begin() + border + dst_len);
                right = std::vector<float>(right.begin() + border, right.begin() + border + dst_len);
            }
        }

        if (args.normalize) {
            for (int stem_id = 0; stem_id < model_num_stems; ++stem_id) {
                denormalize_audio(
                    stems_out_left[static_cast<size_t>(stem_id)],
                    stems_out_right[static_cast<size_t>(stem_id)],
                    stats
                );
            }
        }

        fs::create_directories(args.output_dir);
        const std::string input_stem = fs::path(args.input_wav).stem().string();
        std::vector<std::string> saved_paths;
        saved_paths.reserve(static_cast<size_t>(model_num_stems));
        for (int stem_id = 0; stem_id < model_num_stems; ++stem_id) {
            const std::string& stem_name = stem_names[static_cast<size_t>(stem_id)];
            const std::string out_path =
                (fs::path(args.output_dir) / (input_stem + "_" + stem_name + ".wav")).string();
            write_wav_pcm16(
                out_path,
                stems_out_left[static_cast<size_t>(stem_id)],
                stems_out_right[static_cast<size_t>(stem_id)],
                audio.sample_rate
            );
            saved_paths.push_back(out_path);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        const auto infer_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_infer_end - t_infer_start).count();
        const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

        for (size_t i = 0; i < saved_paths.size(); ++i) {
            std::cout << "Saved stem[" << i << "] (" << stem_names[i] << "): " << saved_paths[i] << "\n";
        }
        std::cout << "Inference time: " << infer_ms << " ms\n";
        std::cout << "Total time: " << total_ms << " ms\n";
        const std::time_t wall_end = std::time(nullptr);
        std::cout << "End time: " << format_local_time(wall_end) << "\n";

        if (args.hold_console) {
            wait_for_enter_to_exit();
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        const std::time_t wall_end = std::time(nullptr);
        std::cout << "End time: " << format_local_time(wall_end) << "\n";
        std::cout << "Elapsed wall time: " << (wall_end - wall_start) << " sec\n";
        if (hold_console) {
            wait_for_enter_to_exit();
        }
        return 1;
    }
}
