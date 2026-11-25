// Chapter 0 — GPUs, Apple Silicon, and the Roofline
// Compile from the repo root:
//   typst compile --root . book/ch00-roofline/ch00.typ book/pdf/ch00-roofline.pdf
#import "../template.typ": *
#show: chapter.with(
  number: 0,
  title: "GPUs, Apple Silicon, and the Roofline",
  subtitle: "Measuring the machine before we try to beat it",
  commit: "c8df901",
)

#include "part1.typ"
#include "part2.typ"
#include "part3.typ"
