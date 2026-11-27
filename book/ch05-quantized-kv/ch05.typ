// Chapter 5 — Quantizing the Cache
// Compile from the repo root:
//   typst compile --root . book/ch05-quantized-kv/ch05.typ book/pdf/ch05-quantized-kv.pdf
#import "../template.typ": *
#show: chapter.with(
  number: 5,
  title: "Quantizing the Cache",
  subtitle: "int8, int4, and why keys are not values",
  commit: "8b8b894",
)

#include "part1.typ"
#include "part2.typ"
#include "part3.typ"
