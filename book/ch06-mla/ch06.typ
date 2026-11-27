// Chapter 6 — Multi-head Latent Attention
// Compile from the repo root:
//   typst compile --root . book/ch06-mla/ch06.typ book/pdf/ch06-mla.pdf
#import "../template.typ": *
#show: chapter.with(
  number: 6,
  title: "Multi-head Latent Attention",
  subtitle: "Compressing the cache, absorbing the weights, and meeting the matrix unit",
  commit: "8b8b894",
)

#include "part1.typ"
#include "part2.typ"
#include "part3.typ"
