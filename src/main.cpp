// Real-time detect-and-track pipeline.
//
//   capture thread --> [frame queue] --> detect thread --> [result queue] --> main thread
//   (camera or file)                     (ONNX Runtime)                       (SORT tracker,
//                                                                              drawing, output)
//
// Each stage runs on its own thread, so the camera keeps being read while the
// model is busy. The queues are bounded: for a live camera a full frame queue
// drops its oldest frame, so the picture you see is never far behind.
//
// Usage:
//   rt_track --source 0 --model models/yolo11n_int8.onnx --show
//   rt_track --source video.mp4 --model models/yolo11n_int8.onnx --out tracked.mp4
//   rt_track --source http://192.168.1.20:8080/video --model ... --classes 0
// Run with --help for every option.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "bounded_queue.hpp"
#include "detector.hpp"
#include "stats.hpp"
#include "tracker.hpp"

namespace {
using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Options {
    std::string source = "0", model, out, csv, device = "unknown";
    std::string mode = "pipeline";  // or "sequential"
    std::string policy = "auto";    // "drop", "block", or "auto"
    std::vector<int> classes;       // empty = all classes
    float conf = 0.35f, nms_iou = 0.45f;
    int queue = 4, ort_threads = 0, max_frames = 0;
    bool show = false, pace = false;
    SortParams sort{3, 3, 0.3};     // max_age, min_hits, IoU threshold
};

const char* kHelp =
    "rt_track: real-time detection and tracking\n"
    "  --source S        camera index (0), video file, or stream URL        [0]\n"
    "  --model PATH      YOLO11 ONNX model (required)\n"
    "  --classes LIST    class indices to keep, e.g. 0 or 0,2 (COCO: 0 = person) [all]\n"
    "  --conf X          detection confidence threshold                     [0.35]\n"
    "  --mode M          pipeline (three threads) or sequential (one loop)  [pipeline]\n"
    "  --policy P        drop (drop oldest frame when full), block, or auto [auto]\n"
    "                    auto = drop for cameras, streams and --pace; block for files\n"
    "  --pace            play a video file at its own frame rate, like a camera\n"
    "  --queue N         capacity of each queue                             [4]\n"
    "  --ort-threads N   ONNX Runtime threads, 0 = let it choose            [0]\n"
    "  --max-age N --min-hits N --track-iou X   tracker settings            [3, 3, 0.3]\n"
    "  --max-frames N    stop after N frames, 0 = no limit                  [0]\n"
    "  --out PATH        write the annotated video (.mp4)\n"
    "  --show            show a live window (press q to quit)\n"
    "  --csv PATH        append a summary row\n"
    "  --device NAME     machine name for the summary\n";

bool parse(int argc, char** argv, Options& o) {
    std::map<std::string, std::string> kv;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") return false;
        if (a == "--show") { o.show = true; continue; }
        if (a == "--pace") { o.pace = true; continue; }
        if (a.rfind("--", 0) != 0 || i + 1 >= argc) throw std::runtime_error("Bad option: " + a);
        kv[a] = argv[++i];
    }
    auto take = [&](const char* k, std::string& dst) { if (kv.count(k)) dst = kv[k]; };
    take("--source", o.source); take("--model", o.model); take("--out", o.out); take("--csv", o.csv);
    take("--device", o.device); take("--mode", o.mode); take("--policy", o.policy);
    if (kv.count("--conf")) o.conf = std::stof(kv["--conf"]);
    if (kv.count("--queue")) o.queue = std::stoi(kv["--queue"]);
    if (kv.count("--ort-threads")) o.ort_threads = std::stoi(kv["--ort-threads"]);
    if (kv.count("--max-frames")) o.max_frames = std::stoi(kv["--max-frames"]);
    if (kv.count("--max-age")) o.sort.max_age = std::stoi(kv["--max-age"]);
    if (kv.count("--min-hits")) o.sort.min_hits = std::stoi(kv["--min-hits"]);
    if (kv.count("--track-iou")) o.sort.iou_threshold = std::stod(kv["--track-iou"]);
    if (kv.count("--classes")) {
        std::stringstream ss(kv["--classes"]);
        for (std::string part; std::getline(ss, part, ',');) o.classes.push_back(std::stoi(part));
    }
    if (o.model.empty()) throw std::runtime_error("--model is required");
    if (o.mode != "pipeline" && o.mode != "sequential") throw std::runtime_error("--mode must be pipeline or sequential");
    if (o.policy != "auto" && o.policy != "drop" && o.policy != "block") throw std::runtime_error("--policy must be drop, block or auto");
    if (o.queue < 1) throw std::runtime_error("--queue must be at least 1");
    return true;
}

bool all_digits(const std::string& s) {
    return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

struct Frame {
    cv::Mat image;
    long index = 0;
    Clock::time_point captured;  // when the frame left the camera or file
    double read_ms = 0;
};

struct Detected {
    Frame frame;
    std::vector<Detection> dets;
    DetectTiming timing;
};

struct Totals {
    Series read, pre, infer, post, track, draw, latency;
    long frames_out = 0;
    long boxes_out = 0;
};

// Runs the tracker on one frame's detections, draws the result and records timings.
void track_and_draw(Detected& d, SortTracker& tracker, Totals& totals, const Options& o,
                    cv::VideoWriter& writer, std::atomic<bool>& stop) {
    auto t = Clock::now();
    std::vector<Box> boxes;
    boxes.reserve(d.dets.size());
    for (const Detection& det : d.dets) boxes.push_back(Box{det.x1, det.y1, det.x2, det.y2});
    const std::vector<TrackedBox> tracks = tracker.update(boxes);
    const double track_ms = ms_between(t, Clock::now());

    t = Clock::now();
    if (writer.isOpened() || o.show) {
        for (const TrackedBox& tb : tracks) {
            // A fixed colour per id, so one object keeps its colour.
            const cv::Scalar colour((tb.id * 67) % 256, (tb.id * 131) % 256, (tb.id * 197) % 256);
            const cv::Point p1(static_cast<int>(tb.box.x1), static_cast<int>(tb.box.y1));
            const cv::Point p2(static_cast<int>(tb.box.x2), static_cast<int>(tb.box.y2));
            cv::rectangle(d.frame.image, p1, p2, colour, 2);
            cv::putText(d.frame.image, "id " + std::to_string(tb.id), cv::Point(p1.x, std::max(p1.y - 6, 14)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, colour, 2);
        }
        if (writer.isOpened()) writer.write(d.frame.image);
        if (o.show) {
            cv::imshow("rt_track (press q to quit)", d.frame.image);
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27) stop = true;
        }
    }
    const double draw_ms = ms_between(t, Clock::now());

    totals.read.add(d.frame.read_ms);
    totals.pre.add(d.timing.pre_ms);
    totals.infer.add(d.timing.infer_ms);
    totals.post.add(d.timing.post_ms);
    totals.track.add(track_ms);
    totals.draw.add(draw_ms);
    totals.latency.add(ms_between(d.frame.captured, Clock::now()));  // camera to finished frame
    ++totals.frames_out;
    totals.boxes_out += static_cast<long>(tracks.size());
}
}  // namespace

int main(int argc, char** argv) {
    try {
        Options o;
        if (!parse(argc, argv, o)) {
            std::fputs(kHelp, stdout);
            return 0;
        }

        cv::VideoCapture cap;
        const bool is_camera = all_digits(o.source);
        if (is_camera) cap.open(std::stoi(o.source)); else cap.open(o.source);
        if (!cap.isOpened()) throw std::runtime_error("Could not open source: " + o.source);
        const bool is_stream = o.source.find("://") != std::string::npos;
        const bool is_file = !is_camera && !is_stream;
        double source_fps = cap.get(cv::CAP_PROP_FPS);
        if (!(source_fps > 1.0 && source_fps < 240.0)) source_fps = 30.0;  // cameras often report 0

        const bool drop = o.policy == "drop" || (o.policy == "auto" && (!is_file || o.pace));
        const auto overflow = drop ? BoundedQueue<Frame>::Overflow::DropOldest : BoundedQueue<Frame>::Overflow::Block;

        Detector detector(o.model, o.ort_threads);
        SortTracker tracker(o.sort);
        cv::VideoWriter writer;
        Totals totals;
        std::atomic<bool> stop{false};
        std::atomic<long> frames_in{0};
        std::size_t dropped = 0;

        // Reads one frame. Returns false at the end of the source.
        const auto wall_start = Clock::now();
        auto read_frame = [&](Frame& f) {
            if (stop || (o.max_frames > 0 && frames_in >= o.max_frames)) return false;
            if (is_file && o.pace) {
                // Hold each frame back until its own time, as a camera would deliver it.
                std::this_thread::sleep_until(
                    wall_start + std::chrono::duration_cast<Clock::duration>(
                                     std::chrono::duration<double>(frames_in.load() / source_fps)));
            }
            const auto t = Clock::now();
            cv::Mat image;
            if (!cap.read(image) || image.empty()) return false;
            f.image = image;  // cv::Mat is reference counted; this shares the pixels, no copy
            f.captured = Clock::now();
            f.read_ms = ms_between(t, f.captured);
            f.index = frames_in++;
            return true;
        };
        auto open_writer = [&](const cv::Mat& first) {
            if (o.out.empty() || writer.isOpened()) return;
            writer.open(o.out, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), source_fps, first.size());
            if (!writer.isOpened()) throw std::runtime_error("Could not write " + o.out);
        };

        if (o.mode == "sequential") {
            // Baseline: one loop does everything, so the camera waits for the model.
            Frame f;
            while (read_frame(f)) {
                Detected d{f, {}, {}};
                d.dets = detector.detect(d.frame.image, o.conf, o.nms_iou, o.classes, &d.timing);
                open_writer(d.frame.image);
                track_and_draw(d, tracker, totals, o, writer, stop);
            }
        } else {
            BoundedQueue<Frame> frame_queue(o.queue, overflow);
            BoundedQueue<Detected> result_queue(o.queue, BoundedQueue<Detected>::Overflow::Block);
            std::mutex error_mutex;
            std::string error;
            auto fail = [&](const std::string& what) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (error.empty()) error = what;
                stop = true;
            };

            std::thread capture_thread([&] {
                try {
                    Frame f;
                    while (read_frame(f) && frame_queue.push(std::move(f))) f = Frame{};
                } catch (const std::exception& e) {
                    fail(std::string("capture: ") + e.what());
                }
                frame_queue.close();  // tells the detect thread no more frames are coming
            });

            std::thread detect_thread([&] {
                try {
                    while (auto f = frame_queue.pop()) {
                        Detected d{std::move(*f), {}, {}};
                        d.dets = detector.detect(d.frame.image, o.conf, o.nms_iou, o.classes, &d.timing);
                        if (!result_queue.push(std::move(d))) break;
                    }
                } catch (const std::exception& e) {
                    fail(std::string("detect: ") + e.what());
                    frame_queue.close();
                }
                result_queue.close();
            });

            // The main thread tracks and draws. Windows must be driven from the
            // main thread on macOS, which is why display lives here.
            while (auto d = result_queue.pop()) {
                if (stop) continue;  // keep draining so the other threads can finish
                open_writer(d->frame.image);
                track_and_draw(*d, tracker, totals, o, writer, stop);
            }
            capture_thread.join();
            detect_thread.join();
            dropped = frame_queue.dropped();
            if (!error.empty()) throw std::runtime_error(error);
        }

        const double wall_s = ms_between(wall_start, Clock::now()) / 1000.0;
        const double fps = totals.frames_out > 0 ? totals.frames_out / wall_s : 0.0;
        const char* source_kind = is_camera ? "camera" : is_stream ? "stream" : (o.pace ? "file (paced)" : "file");
        const char* policy = o.mode == "sequential" ? "none" : (drop ? "drop" : "block");

        std::printf("source        %s (%s), %.0f fps nominal\n", o.source.c_str(), source_kind, source_fps);
        std::printf("mode          %s, queue policy %s, ONNX Runtime threads %s\n", o.mode.c_str(), policy,
                    o.ort_threads > 0 ? std::to_string(o.ort_threads).c_str() : "default");
        std::printf("frames        read %ld, processed %ld, dropped %zu\n", frames_in.load(), totals.frames_out, dropped);
        std::printf("throughput    %.1f frames per second over %.1f s\n", fps, wall_s);
        std::printf("latency       camera to finished frame: median %.1f ms, 95th percentile %.1f ms\n",
                    totals.latency.median(), totals.latency.p95());
        std::printf("per stage     median ms: read %.2f | preprocess %.2f | inference %.2f | postprocess %.2f | track %.3f | draw+output %.2f\n",
                    totals.read.median(), totals.pre.median(), totals.infer.median(), totals.post.median(),
                    totals.track.median(), totals.draw.median());
        std::printf("tracks        %.1f tracked boxes per frame on average\n",
                    totals.frames_out > 0 ? static_cast<double>(totals.boxes_out) / totals.frames_out : 0.0);

        if (!o.csv.empty()) {
            const bool is_new = !std::ifstream(o.csv).good();
            std::ofstream out(o.csv, std::ios::app);
            if (!out) throw std::runtime_error("Could not write " + o.csv);
            if (is_new)
                out << "device,source,model,mode,policy,ort_threads,frames_read,frames_processed,dropped,fps,"
                       "latency_p50_ms,latency_p95_ms,read_ms,pre_ms,infer_ms,post_ms,track_ms,draw_ms\n";
            char line[640];
            std::snprintf(line, sizeof(line), "%s,%s,%s,%s,%s,%d,%ld,%ld,%zu,%.1f,%.1f,%.1f,%.2f,%.2f,%.2f,%.2f,%.3f,%.2f\n",
                          o.device.c_str(), source_kind, o.model.c_str(), o.mode.c_str(), policy, o.ort_threads,
                          frames_in.load(), totals.frames_out, dropped, fps, totals.latency.median(),
                          totals.latency.p95(), totals.read.median(), totals.pre.median(), totals.infer.median(),
                          totals.post.median(), totals.track.median(), totals.draw.median());
            out << line;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
