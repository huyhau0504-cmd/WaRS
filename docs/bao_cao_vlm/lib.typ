// Hộp ghi chú
#let note(title: "Ghi nhớ", body) = block(fill: rgb("#e7f1fb"), stroke: (left: 3pt + rgb("#2f6fa8")),
  inset: 9pt, radius: 3pt, width: 100%)[#text(weight: "bold", fill: rgb("#2f6fa8"))[#title.] #body]
#let warn(title: "Cẩn thận", body) = block(fill: rgb("#fbf0e4"), stroke: (left: 3pt + rgb("#c0661a")),
  inset: 9pt, radius: 3pt, width: 100%)[#text(weight: "bold", fill: rgb("#c0661a"))[#title.] #body]
#let why(body) = block(fill: rgb("#eef6ec"), stroke: (left: 3pt + rgb("#3d8b37")),
  inset: 9pt, radius: 3pt, width: 100%)[#text(weight: "bold", fill: rgb("#3d8b37"))[Vì sao?] #body]
#let hl(c) = table.cell(fill: rgb("#fdf3c7"), c)

