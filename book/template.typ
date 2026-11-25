// book/template.typ — shared style for every chapter of the metal-attention book.
//
// Usage (from book/chNN-slug/chNN.typ):
//   #import "../template.typ": *
//   #show: chapter.with(number: 0, title: "...", commit: "abc1234")
//
// Provides: chapter layout, numbered sections/figures/equations, callouts
// (key-idea, pitfall, check), listings (code-listing), exercises + solutions.

#let accent = rgb("#2a78d6")
#let accent-soft = rgb("#e8f1fb")
#let warn = rgb("#c4561f")
#let warn-soft = rgb("#fcefe8")
#let ok = rgb("#1a7f55")
#let ok-soft = rgb("#e7f5ee")
#let ink-2 = rgb("#52514e")
#let rule-c = rgb("#d4d3ce")

#let body-font = "Libertinus Serif"
#let sans-font = "Helvetica Neue"
#let mono-font = "Menlo"

// ---------------------------------------------------------------- callouts
#let _callout(title, fill, stroke, icon, body) = block(
  width: 100%,
  fill: fill,
  stroke: (left: 2.5pt + stroke),
  inset: (left: 12pt, right: 10pt, top: 8pt, bottom: 9pt),
  radius: (right: 3pt),
  breakable: true,
  [
    #text(font: sans-font, weight: "bold", size: 8.5pt, fill: stroke)[#icon #upper(title)]
    #v(-3pt)
    #body
  ],
)

#let key-idea(body) = _callout("Key idea", accent-soft, accent, "◆", body)
#let pitfall(body) = _callout("Common pitfall", warn-soft, warn, "▲", body)
#let check(body) = _callout("Check your understanding", ok-soft, ok, "?", body)
#let aside(title, body) = _callout(title, rgb("#f3f2ee"), ink-2, "•", body)

// ---------------------------------------------------------------- listings
// A code listing from the repo. `file` is the repo path; `lines` an optional
// "a–b" string. Listings are figures of kind "listing", numbered separately.
#let code-listing(file, body, lines: none, caption: none) = figure(
  kind: "listing",
  supplement: [Listing],
  caption: if caption != none { caption } else {
    [#raw(file)#if lines != none [, lines #lines]]
  },
  block(
    width: 100%,
    fill: rgb("#f7f7f5"),
    stroke: 0.5pt + rule-c,
    inset: 8pt,
    radius: 2pt,
    {
      set text(size: 7.6pt)
      set align(left)
      body
    },
  ),
)

// Number the lines of a verbatim listing with the source file's line numbers,
// starting at `start`. Each line is a grid row, so a line too long for the
// listing wraps with a hanging indent under the code column, not under the gutter.
#let numbered(start, body) = {
  show raw.where(block: true): it => grid(
    columns: (1.7em, 1fr),
    column-gutter: 0.8em,
    row-gutter: 0.62em,
    ..it.lines.map(l => (
      align(right, text(fill: ink-2, str(l.number + start - 1))),
      // Continuation rows of a wrapped line hang 4 columns past the line's own indentation.
      par(hanging-indent: (l.text.find(regex("^ *")).len() + 4) * 0.602em, l.body),
    )).flatten(),
  )
  body
}

// ---------------------------------------------------------------- exercises
#let _ex-counter = counter("exercise")
#let exercise(level, body) = {
  _ex-counter.step()
  let tag = (easy: ("Easy", ok), medium: ("Medium", accent), hard: ("Hard", warn)).at(level)
  block(above: 1.1em, below: 0.9em, breakable: true)[
    #text(font: sans-font, weight: "bold", size: 9pt)[Exercise #context _ex-counter.display()]
    #h(4pt)
    #box(fill: tag.at(1).lighten(85%), inset: (x: 4pt, y: 2pt), radius: 2pt,
      text(font: sans-font, size: 7pt, weight: "bold", fill: tag.at(1))[#upper(tag.at(0))])
    #h(4pt)
    #body
  ]
}

#let _sol-counter = counter("solution")
#let solution(body) = {
  _sol-counter.step()
  block(above: 1em, below: 0.8em, breakable: true)[
    #text(font: sans-font, weight: "bold", size: 9pt)[Solution #context _sol-counter.display()]
    #h(6pt)
    #body
  ]
}

// ---------------------------------------------------------------- glossary
#let glossary(..entries) = {
  let items = entries.pos()
  grid(
    columns: (auto, 1fr),
    column-gutter: 12pt,
    row-gutter: 7pt,
    ..items.map(((term, def)) => (text(weight: "bold", term), def)).flatten()
  )
}

// ---------------------------------------------------------------- objectives
#let objectives(..items) = block(
  width: 100%,
  stroke: 0.6pt + rule-c,
  inset: 12pt,
  radius: 3pt,
  [
    #text(font: sans-font, weight: "bold", size: 9pt)[AFTER THIS CHAPTER YOU CAN …]
    #v(-2pt)
    #list(..items.pos())
  ],
)

// ---------------------------------------------------------------- chapter
#let chapter(number: 0, title: "", subtitle: none, commit: none, body) = {
  set document(title: [Chapter #number — #title], author: "metal-attention")
  set page(
    paper: "us-letter",
    margin: (x: 1.05in, top: 1in, bottom: 1in),
    numbering: "1",
    header: context {
      if counter(page).get().first() > 1 {
        set text(font: sans-font, size: 7.5pt, fill: ink-2)
        [Chapter #number · #title]
        h(1fr)
        [metal-attention]
        v(-6pt)
        line(length: 100%, stroke: 0.4pt + rule-c)
      }
    },
    footer: context {
      set text(font: sans-font, size: 8pt, fill: ink-2)
      h(1fr)
      counter(page).display("1")
      h(1fr)
    },
  )
  set text(font: body-font, size: 10.5pt, lang: "en")
  set par(justify: true, leading: 0.62em, spacing: 1.05em)
  show raw: set text(font: mono-font)
  // Inline code scales with its context (captions, figure labels, small print);
  // block code keeps a fixed size.
  show raw.where(block: false): set text(size: 0.82em)
  show raw.where(block: true): set text(size: 8.6pt)
  show raw.where(block: false): box.with(fill: rgb("#f3f2ee"), inset: (x: 2pt), outset: (y: 2pt), radius: 1.5pt)

  // Numbering: sections N.1, N.1.1; equations (N.k); figures N.k.
  set heading(numbering: (..n) => {
    let n = n.pos()
    if n.len() <= 3 { numbering("1.1.1", number, ..n) }
  })
  show heading.where(level: 1): it => {
    v(1.2em)
    block(text(font: sans-font, size: 15pt, weight: "bold", it))
    v(0.3em)
  }
  show heading.where(level: 2): it => {
    v(0.6em)
    block(text(font: sans-font, size: 11.5pt, weight: "bold", it))
  }
  show heading.where(level: 3): it => block(text(font: sans-font, size: 10pt, weight: "bold", it))
  set math.equation(numbering: n => numbering("(1.1)", number, n))
  set figure(numbering: n => numbering("1.1", number, n))
  show figure.caption: set text(size: 9pt)
  show figure: set block(breakable: false)
  show figure.where(kind: "listing"): set block(breakable: true)
  // Listing captions go on top, so a listing split across pages is labelled where it starts.
  show figure.where(kind: "listing"): set figure.caption(position: top)
  show figure.where(kind: "listing"): it => {
    show figure.caption: c => block(sticky: true, c)
    it
  }
  show link: set text(fill: accent)

  // ---- title block
  block(width: 100%, below: 1.6em)[
    #text(font: sans-font, size: 10pt, fill: accent, weight: "bold")[CHAPTER #number]
    #v(-4pt)
    #text(font: sans-font, size: 24pt, weight: "bold")[#title]
    #if subtitle != none {
      v(-10pt)
      text(font: sans-font, size: 12pt, fill: ink-2)[#subtitle]
    }
    #v(-4pt)
    #line(length: 100%, stroke: 1pt + accent)
    #if commit != none {
      v(-6pt)
      text(font: sans-font, size: 8pt, fill: ink-2)[Code listings and results in this chapter are taken from commit #raw(commit) of the metal-attention repository.]
    }
  ]
  body
}

// Headings for the chapter appendix (solutions): lettered.
#let appendix(body) = {
  pagebreak()
  counter(heading).update(0)
  set heading(numbering: (..n) => {
    let n = n.pos()
    if n.len() == 1 { "Appendix " + numbering("A", ..n) + ":" } else { numbering("A.1", ..n) }
  })
  body
}
