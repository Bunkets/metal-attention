// Chapter 4 — Paging the KV Cache
// Compile from the repo root:
//   typst compile --root . book/ch04-paged-kv/ch04.typ book/pdf/ch04-paged-kv.pdf
#import "../template.typ": *
#show: chapter.with(
  number: 4,
  title: "Paging the KV Cache",
  subtitle: "Virtual memory for attention: block tables, sharing, and copy-on-write",
  commit: "1808ef2",
)

#include "part1.typ"
#include "part2.typ"
#include "part3.typ"
