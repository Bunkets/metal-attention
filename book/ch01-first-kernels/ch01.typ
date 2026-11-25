// Chapter 1 — Writing Your First Metal Kernels
// Compile from the repo root:
//   typst compile --root . book/ch01-first-kernels/ch01.typ book/pdf/ch01-first-kernels.pdf
#import "../template.typ": *
#show: chapter.with(
  number: 1,
  title: "Writing Your First Metal Kernels",
  subtitle: "Vector add, reductions, and a numerically stable softmax",
  commit: "9cea1a5",
)

#include "part1.typ"
#include "part2.typ"
#include "part3.typ"
