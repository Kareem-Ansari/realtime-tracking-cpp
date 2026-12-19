#include "hungarian.hpp"

#include <limits>

namespace {
// Solves the case rows <= columns, where every row gets a column.
//
// Idea: keep a "potential" u for each row and v for each column so that
// u[r] + v[c] <= cost[r][c] always holds. Pairs where it holds with equality
// are "tight". Rows are added one at a time; for each new row we grow a tree
// of tight pairs until it reaches a free column, shifting the potentials by
// the smallest slack whenever the tree is stuck. Flipping the pairs along the
// path found then gives every row in the tree a column.
// Arrays are 1-based; index 0 is a dummy used as the starting point.
std::vector<int> solve(const std::vector<std::vector<double>>& cost, int n, int m) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
    std::vector<int> row_of_col(m + 1, 0);  // 0 = column is free
    std::vector<int> prev_col(m + 1, 0);    // previous column on the path to each column

    for (int row = 1; row <= n; ++row) {
        row_of_col[0] = row;
        int col = 0;
        std::vector<double> slack(m + 1, inf);  // smallest cost - u - v seen for each column
        std::vector<char> in_tree(m + 1, 0);
        do {
            in_tree[col] = 1;
            const int r = row_of_col[col];
            double delta = inf;
            int next_col = 0;
            for (int c = 1; c <= m; ++c) {
                if (in_tree[c]) continue;
                const double reduced = cost[r - 1][c - 1] - u[r] - v[c];
                if (reduced < slack[c]) {
                    slack[c] = reduced;
                    prev_col[c] = col;
                }
                if (slack[c] < delta) {
                    delta = slack[c];
                    next_col = c;
                }
            }
            // Shift potentials so the closest outside column becomes tight.
            for (int c = 0; c <= m; ++c) {
                if (in_tree[c]) {
                    u[row_of_col[c]] += delta;
                    v[c] -= delta;
                } else {
                    slack[c] -= delta;
                }
            }
            col = next_col;
        } while (row_of_col[col] != 0);  // stop when we reach a free column

        // Walk back along the path, moving each row to the next column.
        do {
            const int before = prev_col[col];
            row_of_col[col] = row_of_col[before];
            col = before;
        } while (col != 0);
    }

    std::vector<int> col_of_row(n, -1);
    for (int c = 1; c <= m; ++c)
        if (row_of_col[c] != 0) col_of_row[row_of_col[c] - 1] = c - 1;
    return col_of_row;
}
}  // namespace

std::vector<int> hungarian(const std::vector<std::vector<double>>& cost) {
    const int rows = static_cast<int>(cost.size());
    if (rows == 0) return {};
    const int cols = static_cast<int>(cost[0].size());
    if (cols == 0) return std::vector<int>(rows, -1);

    if (rows <= cols) return solve(cost, rows, cols);

    // More rows than columns: solve the flipped problem and flip the answer back.
    std::vector<std::vector<double>> flipped(cols, std::vector<double>(rows));
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) flipped[c][r] = cost[r][c];
    const std::vector<int> row_of_col = solve(flipped, cols, rows);
    std::vector<int> col_of_row(rows, -1);
    for (int c = 0; c < cols; ++c) col_of_row[row_of_col[c]] = c;
    return col_of_row;
}
