// Generated EKF transition sparsity supports
pub const F_MAX_ROW_NONZERO: usize = 6;
pub const F_ROW_COUNTS: [usize; ERROR_STATES] = [
    2, 2, 2, 6, 6, 6, 4, 4, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];
pub const F_ROW_COLS: [[usize; F_MAX_ROW_NONZERO]; ERROR_STATES] = [
    [0, 3, 0, 0, 0, 0],
    [1, 4, 0, 0, 0, 0],
    [2, 5, 0, 0, 0, 0],
    [3, 7, 8, 9, 10, 11],
    [4, 6, 8, 9, 10, 11],
    [5, 6, 7, 9, 10, 11],
    [6, 12, 13, 14, 0, 0],
    [7, 12, 13, 14, 0, 0],
    [8, 12, 13, 14, 0, 0],
    [9, 0, 0, 0, 0, 0],
    [10, 0, 0, 0, 0, 0],
    [11, 0, 0, 0, 0, 0],
    [12, 0, 0, 0, 0, 0],
    [13, 0, 0, 0, 0, 0],
    [14, 0, 0, 0, 0, 0],
    [15, 0, 0, 0, 0, 0],
    [16, 0, 0, 0, 0, 0],
    [17, 0, 0, 0, 0, 0],
];

pub const G_MAX_ROW_NONZERO: usize = 3;
pub const G_ROW_COUNTS: [usize; ERROR_STATES] = [
    0, 0, 0, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];
pub const G_ROW_COLS: [[usize; G_MAX_ROW_NONZERO]; ERROR_STATES] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
    [3, 4, 5],
    [3, 4, 5],
    [3, 4, 5],
    [6, 0, 0],
    [7, 0, 0],
    [8, 0, 0],
    [9, 0, 0],
    [10, 0, 0],
    [11, 0, 0],
    [12, 0, 0],
    [13, 0, 0],
    [14, 0, 0],
];

