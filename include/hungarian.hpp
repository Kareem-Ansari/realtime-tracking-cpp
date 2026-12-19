// The Hungarian algorithm: the cheapest way to pair up rows and columns.
#pragma once
#include <vector>

// cost[r][c] is the cost of pairing row r with column c; every row must have
// the same number of columns. Returns, for each row, the column it is paired
// with, or -1 if it is left unpaired (only happens when there are more rows
// than columns). Each column is used at most once, and the total cost of the
// pairs is the smallest possible. Runs in O(n^3).
std::vector<int> hungarian(const std::vector<std::vector<double>>& cost);
