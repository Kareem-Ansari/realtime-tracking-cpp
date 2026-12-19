#include "detector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace {
double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
}  // namespace

Letterbox letterbox_for(int image_w, int image_h, int input_w, int input_h) {
    const float scale = std::min(static_cast<float>(input_w) / image_w, static_cast<float>(input_h) / image_h);
    const int new_w = static_cast<int>(std::round(image_w * scale));
    const int new_h = static_cast<int>(std::round(image_h * scale));
    // Same rounding as Ultralytics, so the padding matches what the model was trained with.
    const float pad_x = std::round((input_w - new_w) / 2.0f - 0.1f);
    const float pad_y = std::round((input_h - new_h) / 2.0f - 0.1f);
    return Letterbox{scale, pad_x, pad_y};
}

std::vector<Detection> decode(const float* out, int channels, int boxes, float conf_threshold,
                              const Letterbox& lb, float image_w, float image_h,
                              const std::vector<int>& keep_classes) {
    std::vector<Detection> dets;
    const int num_classes = channels - 4;
    for (int i = 0; i < boxes; ++i) {
        // Value for (row c, box i) sits at out[c * boxes + i].
        int best = 0;
        float best_score = out[4 * boxes + i];
        for (int c = 1; c < num_classes; ++c) {
            const float s = out[(4 + c) * boxes + i];
            if (s > best_score) {
                best_score = s;
                best = c;
            }
        }
        if (best_score <= conf_threshold) continue;
        if (!keep_classes.empty() &&
            std::find(keep_classes.begin(), keep_classes.end(), best) == keep_classes.end())
            continue;

        const float cx = out[0 * boxes + i], cy = out[1 * boxes + i];
        const float w = out[2 * boxes + i], h = out[3 * boxes + i];
        // Undo the letterbox: remove the padding, then divide by the scale.
        Detection d;
        d.x1 = std::clamp((cx - w / 2 - lb.pad_x) / lb.scale, 0.0f, image_w);
        d.y1 = std::clamp((cy - h / 2 - lb.pad_y) / lb.scale, 0.0f, image_h);
        d.x2 = std::clamp((cx + w / 2 - lb.pad_x) / lb.scale, 0.0f, image_w);
        d.y2 = std::clamp((cy + h / 2 - lb.pad_y) / lb.scale, 0.0f, image_h);
        d.score = best_score;
        d.cls = best;
        if (d.x2 > d.x1 && d.y2 > d.y1) dets.push_back(d);
    }
    return dets;
}

float iou(const Detection& a, const Detection& b) {
    const float iw = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float ih = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float inter = iw * ih;
    const float uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold) {
    std::stable_sort(dets.begin(), dets.end(),
                     [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    for (const Detection& d : dets) {
        bool overlaps_a_kept_box = false;
        for (const Detection& k : kept) {
            if (iou(d, k) > iou_threshold) {
                overlaps_a_kept_box = true;
                break;
            }
        }
        if (!overlaps_a_kept_box) kept.push_back(d);
    }
    return kept;
}

Detector::Detector(const std::string& model_path, int threads) : env_(ORT_LOGGING_LEVEL_WARNING, "rt_track") {
    Ort::SessionOptions options;
    if (threads > 0) options.SetIntraOpNumThreads(threads);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, model_path.c_str(), options);

    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
    const auto in_shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto out_shape = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() != 4 || in_shape[1] != 3 || in_shape[2] <= 0 || in_shape[3] <= 0)
        throw std::runtime_error("Expected a fixed input of shape [1, 3, height, width]");
    if (out_shape.size() != 3 || out_shape[1] <= 4 || out_shape[2] <= 0)
        throw std::runtime_error("Expected an output of shape [1, 4 + classes, boxes]");
    in_h_ = static_cast<int>(in_shape[2]);
    in_w_ = static_cast<int>(in_shape[3]);
    channels_ = static_cast<int>(out_shape[1]);
    boxes_ = static_cast<int>(out_shape[2]);
}

std::vector<float> Detector::preprocess(const cv::Mat& bgr, Letterbox& lb) const {
    lb = letterbox_for(bgr.cols, bgr.rows, in_w_, in_h_);
    const int new_w = static_cast<int>(std::round(bgr.cols * lb.scale));
    const int new_h = static_cast<int>(std::round(bgr.rows * lb.scale));

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(new_w, new_h));
    cv::Mat canvas(in_h_, in_w_, CV_8UC3, cv::Scalar(114, 114, 114));  // grey padding
    resized.copyTo(canvas(cv::Rect(static_cast<int>(lb.pad_x), static_cast<int>(lb.pad_y), new_w, new_h)));

    // BGR, height x width x channel  ->  RGB, channel x height x width, scaled to 0..1.
    const int plane = in_w_ * in_h_;
    std::vector<float> input(3 * plane);
    for (int y = 0; y < in_h_; ++y) {
        const unsigned char* row = canvas.ptr<unsigned char>(y);
        for (int x = 0; x < in_w_; ++x) {
            input[0 * plane + y * in_w_ + x] = row[3 * x + 2] / 255.0f;  // R
            input[1 * plane + y * in_w_ + x] = row[3 * x + 1] / 255.0f;  // G
            input[2 * plane + y * in_w_ + x] = row[3 * x + 0] / 255.0f;  // B
        }
    }
    return input;
}

std::vector<Detection> Detector::detect(const cv::Mat& bgr, float conf, float iou_thr,
                                        const std::vector<int>& keep_classes, DetectTiming* timing) {
    auto t = std::chrono::steady_clock::now();
    Letterbox lb{};
    const std::vector<float> input = preprocess(bgr, lb);
    const double pre = ms_since(t);

    t = std::chrono::steady_clock::now();
    const std::array<int64_t, 4> shape{1, 3, in_h_, in_w_};
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        memory, const_cast<float*>(input.data()), input.size(), shape.data(), shape.size());
    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);
    const float* out = outputs[0].GetTensorData<float>();
    const double inf = ms_since(t);

    t = std::chrono::steady_clock::now();
    auto dets = nms(decode(out, channels_, boxes_, conf, lb, static_cast<float>(bgr.cols),
                           static_cast<float>(bgr.rows), keep_classes),
                    iou_thr);
    const double post = ms_since(t);

    if (timing) *timing = DetectTiming{pre, inf, post};
    return dets;
}
