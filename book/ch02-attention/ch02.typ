// Chapter 2 — Attention from Scratch
// Compile from the repo root:
//   typst compile --root . book/ch02-attention/ch02.typ book/pdf/ch02-attention.pdf
#import "../template.typ": *
#show: chapter.with(
  number: 2,
  title: "Attention from Scratch",
  subtitle: "The math, the KV cache, and a first decode kernel",
  commit: "7abc061",
)

#include "part1.typ"
#include "part2.typ"
#include "part3.typ"
