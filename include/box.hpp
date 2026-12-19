// A bounding box as two corners, and the overlap measure the tracker matches on.
#pragma once

struct Box {
    double x1 = 0, y1 = 0, x2 = 0, y2 = 0;  // top-left and bottom-right corners, in pixels
};

// Intersection over union: 1 for identical boxes, 0 for boxes that do not overlap.
double iou(const Box& a, const Box& b);
