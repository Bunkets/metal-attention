// Chapter 7 — From Kernel to Model
// Compile from the repo root:
//   typst compile --root . book/ch07-kernel-to-model/ch07.typ book/pdf/ch07-kernel-to-model.pdf
#import "../template.typ": *
#show: chapter.with(
  number: 7,
  title: "From Kernel to Model",
  subtitle: "Integration, Amdahl's law, and a retrospective",
  commit: "8b8b894",
)

// One code size for every listing of the chapter.
#show raw.where(block: true): set text(size: 7pt)

#include "part1.typ"
#include "part2.typ"
#include "part3.typ"
