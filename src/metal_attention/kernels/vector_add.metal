// vector_add.metal — the "hello world" of GPU programming.
//
// One thread per output element: thread i computes out[i] = a[i] + b[i].
// The grid is rounded up to a multiple of the threadgroup size, so the last
// threadgroup may contain threads whose index is past the end of the arrays;
// the bounds check makes those threads do nothing.
//
// Template: T (element type). Inputs: a, b (T, length n), n (int).

// @@body
uint i = thread_position_in_grid.x;
if (i < uint(n)) {
    out[i] = a[i] + b[i];
}
