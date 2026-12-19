// Tests for the detector's maths that need no model: letterbox, decoding, NMS.
#include <cmath>
#include <cstdio>
#include <vector>

#include "detector.hpp"

static int failures = 0;
#define CHECK(cond)                                               \
    do {                                                          \
        if (!(cond)) {                                            \
            std::printf("FAILED line %d: %s\n", __LINE__, #cond); \
            ++failures;                                           \
        }                                                         \
    } while (0)

static bool close_to(float a, float b, float tol = 1e-3f) { return std::fabs(a - b) <= tol; }

static void test_letterbox() {
    // A 1280 x 720 frame into a 320 x 320 input: scaled by 0.25 to 320 x 180,
    // then 70 grey rows above and below.
    Letterbox lb = letterbox_for(1280, 720, 320, 320);
    CHECK(close_to(lb.scale, 0.25f));
    CHECK(close_to(lb.pad_x, 0.0f));
    CHECK(close_to(lb.pad_y, 70.0f));

    // A tall 720 x 1280 frame: padding moves to the sides.
    lb = letterbox_for(720, 1280, 320, 320);
    CHECK(close_to(lb.scale, 0.25f));
    CHECK(close_to(lb.pad_x, 70.0f));
    CHECK(close_to(lb.pad_y, 0.0f));

    // A square image needs no padding.
    lb = letterbox_for(200, 200, 320, 320);
    CHECK(close_to(lb.scale, 1.6f));
    CHECK(close_to(lb.pad_x, 0.0f) && close_to(lb.pad_y, 0.0f));
}

static void test_decode() {
    // 3 boxes, 2 classes -> 6 rows of 3 values, in model-input pixels.
    const int channels = 6, boxes = 3;
    const std::vector<float> out = {
        160, 100, 300,    // centre x
        160, 90,  230,    // centre y
        40,  20,  100,    // width
        80,  10,  100,    // height
        0.9f, 0.1f, 0.2f, // class 0
        0.3f, 0.2f, 0.8f, // class 1
    };
    const Letterbox lb = letterbox_for(1280, 720, 320, 320);  // scale 0.25, pad_y 70

    auto dets = decode(out.data(), channels, boxes, 0.25f, lb, 1280, 720, {});
    CHECK(dets.size() == 2);  // the middle box scores 0.2 at best
    CHECK(dets[0].cls == 0 && close_to(dets[0].score, 0.9f));
    CHECK(close_to(dets[0].x1, 560.0f));  // (160 - 20 - 0) / 0.25
    CHECK(close_to(dets[0].y1, 200.0f));  // (160 - 40 - 70) / 0.25
    CHECK(close_to(dets[0].x2, 720.0f));
    CHECK(close_to(dets[0].y2, 520.0f));
    CHECK(dets[1].cls == 1);
    CHECK(close_to(dets[1].x2, 1280.0f));  // clipped to the frame width
    CHECK(close_to(dets[1].y2, 720.0f));   // clipped to the frame height

    // Keeping only class 1 removes the first box.
    dets = decode(out.data(), channels, boxes, 0.25f, lb, 1280, 720, {1});
    CHECK(dets.size() == 1 && dets[0].cls == 1);

    // A box that lies entirely in the grey padding has no area after clipping and is dropped.
    const std::vector<float> in_padding = {160, 20, 40, 20, 0.9f, 0.1f};
    CHECK(decode(in_padding.data(), 6, 1, 0.25f, lb, 1280, 720, {}).empty());
}

static void test_nms() {
    auto kept = nms({{0, 0, 10, 10, 0.6f, 0}, {1, 0, 11, 10, 0.9f, 0}, {50, 50, 60, 60, 0.7f, 0}}, 0.45f);
    CHECK(kept.size() == 2);
    CHECK(close_to(kept[0].score, 0.9f) && close_to(kept[1].score, 0.7f));
    CHECK(close_to(iou({0, 0, 10, 10, 1, 0}, {5, 0, 15, 10, 1, 0}), 50.0f / 150.0f));
    CHECK(close_to(iou({0, 0, 10, 10, 1, 0}, {20, 20, 30, 30, 1, 0}), 0.0f));
}

int main() {
    test_letterbox();
    test_decode();
    test_nms();
    if (failures == 0) std::printf("All detector tests passed\n");
    return failures == 0 ? 0 : 1;
}
