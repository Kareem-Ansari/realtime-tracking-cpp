// Runs a YOLO11 detection model exported to ONNX, on the CPU, with ONNX Runtime.
// Images are letterboxed: scaled to fit the model's input with the aspect ratio
// kept, and padded with grey. Camera frames are wide, so stretching them to a
// square would distort every object.
#pragma once
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

struct Detection {
    float x1, y1, x2, y2;  // corners, in pixels of the original frame
    float score;
    int cls;
};

struct Letterbox {
    float scale;         // original pixels * scale = model-input pixels
    float pad_x, pad_y;  // grey border added on the left and on the top
};

// Works out the scale and padding for an image of image_w x image_h.
Letterbox letterbox_for(int image_w, int image_h, int input_w, int input_h);

// Turns the model's raw output [4 + classes][boxes] into boxes in original
// frame pixels, undoing the letterbox. keep_classes empty = keep every class.
std::vector<Detection> decode(const float* out, int channels, int boxes, float conf_threshold,
                              const Letterbox& lb, float image_w, float image_h,
                              const std::vector<int>& keep_classes);

float iou(const Detection& a, const Detection& b);

// Keeps the best box and removes boxes that overlap it by more than the
// threshold, repeatedly. Sorted by score, highest first.
std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold);

struct DetectTiming {
    double pre_ms = 0, infer_ms = 0, post_ms = 0;
};

class Detector {
public:
    // threads = 0 lets ONNX Runtime choose.
    Detector(const std::string& model_path, int threads);

    std::vector<Detection> detect(const cv::Mat& bgr, float conf, float iou_thr,
                                  const std::vector<int>& keep_classes, DetectTiming* timing = nullptr);

    int input_width() const { return in_w_; }
    int input_height() const { return in_h_; }
    int num_classes() const { return channels_ - 4; }

private:
    std::vector<float> preprocess(const cv::Mat& bgr, Letterbox& lb) const;

    Ort::Env env_;
    Ort::Session session_{nullptr};
    std::string input_name_, output_name_;
    int in_w_ = 0, in_h_ = 0, channels_ = 0, boxes_ = 0;
};
