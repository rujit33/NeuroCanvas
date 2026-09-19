/**
 * Inline SVG icon set. Drawn on a 16-unit grid, 1.5 stroke, currentColor —
 * no emoji, no icon font, no runtime dependency.
 */
import type { ReactElement, SVGProps } from "react";

type Name =
  | "download"
  | "upload"
  | "info"
  | "figure"
  | "check"
  | "group"
  | "ungroup"
  | "trash"
  | "close"
  | "search"
  | "chevron"
  | "wire"
  | "retry"
  | "enter"
  | "spark"
  | "help";

const PATHS: Record<Name, ReactElement> = {
  download: (
    <>
      <path d="M8 2.5v7.5" />
      <path d="M4.75 7.25 8 10.5l3.25-3.25" />
      <path d="M2.75 12.25h10.5" />
    </>
  ),
  upload: (
    <>
      <path d="M8 10.5V3" />
      <path d="M4.75 6.25 8 3l3.25 3.25" />
      <path d="M2.75 12.75h10.5" />
    </>
  ),
  info: (
    <>
      <circle cx="8" cy="8" r="5.75" />
      <path d="M8 7.25v3.5" />
      <path d="M8 5.1v.6" />
    </>
  ),
  figure: (
    <>
      <rect x="2.25" y="2.75" width="11.5" height="10.5" rx="1.5" />
      <path d="M2.25 10.25 5.5 7.5l2.5 2 2-1.5 3.75 2.75" />
      <circle cx="5.75" cy="5.5" r="0.9" />
    </>
  ),
  check: (
    <>
      <circle cx="8" cy="8" r="5.75" />
      <path d="m5.5 8.15 1.8 1.85 3.2-3.9" />
    </>
  ),
  group: (
    <>
      <path d="M2.5 5.25V3.5a1 1 0 0 1 1-1h2.2l1 1.5h4.8a1 1 0 0 1 1 1v.25" />
      <rect x="2.5" y="5.25" width="11" height="8" rx="1" />
    </>
  ),
  ungroup: (
    <>
      <rect x="2.25" y="2.25" width="5.5" height="5.5" rx="1" />
      <path d="M8.25 13.75h5.5M11 11v5.5" transform="translate(0 -2.5)" />
      <rect x="8.25" y="8.25" width="5.5" height="5.5" rx="1" />
    </>
  ),
  trash: (
    <>
      <path d="M2.75 4.25h10.5" />
      <path d="M6.25 4.25V3a.75.75 0 0 1 .75-.75h2a.75.75 0 0 1 .75.75v1.25" />
      <path d="M4.25 4.25 4.9 13a.75.75 0 0 0 .75.7h4.7a.75.75 0 0 0 .75-.7l.65-8.75" />
    </>
  ),
  close: (
    <>
      <path d="m4.25 4.25 7.5 7.5" />
      <path d="m11.75 4.25-7.5 7.5" />
    </>
  ),
  search: (
    <>
      <circle cx="7.25" cy="7.25" r="4.25" />
      <path d="m10.5 10.5 3 3" />
    </>
  ),
  chevron: <path d="m6 3.5 5 4.5-5 4.5" />,
  wire: (
    <>
      <circle cx="3.5" cy="8" r="1.75" />
      <circle cx="12.5" cy="8" r="1.75" />
      <path d="M5.25 8h5.5" />
    </>
  ),
  retry: (
    <>
      <path d="M13 8a5 5 0 1 1-1.6-3.67" />
      <path d="M13.25 2.5v3h-3" />
    </>
  ),
  enter: (
    <>
      <path d="M2.75 8h9" />
      <path d="M8.5 4.75 11.75 8 8.5 11.25" />
      <path d="M13.25 3v10" />
    </>
  ),
  spark: (
    <>
      <path d="M8 2.25 9.3 6.2l3.95 1.3-3.95 1.3L8 12.75 6.7 8.8 2.75 7.5 6.7 6.2z" />
    </>
  ),
  help: (
    <>
      <circle cx="8" cy="8" r="5.75" />
      <path d="M6.4 6.35a1.65 1.65 0 0 1 3.2.55c0 1.1-1.6 1.35-1.6 2.35" />
      <path d="M8 11.35v.4" />
    </>
  ),
};

export function Icon({
  name,
  size = 15,
  ...rest
}: { name: Name; size?: number } & SVGProps<SVGSVGElement>) {
  return (
    <svg
      viewBox="0 0 16 16"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      {...rest}
    >
      {PATHS[name]}
    </svg>
  );
}

/**
 * One distinct geometric mark per block kind — the shape says what the block
 * does to the tensor, so the palette and the canvas read without labels.
 */
const KIND_GLYPHS: Record<string, ReactElement> = {
  // a batch entering the graph
  input: (
    <>
      <path d="M2.5 4.25h4.25M2.5 8h4.25M2.5 11.75h4.25" />
      <path d="M9 8h4.25M11 5.75 13.25 8 11 10.25" />
    </>
  ),
  // kernel sliding over a feature map
  conv: (
    <>
      <rect x="2.5" y="2.5" width="11" height="11" rx="1" />
      <rect x="2.5" y="2.5" width="5" height="5" rx="0.5" fill="currentColor" stroke="none" opacity="0.85" />
      <path d="M7.5 2.5v11M2.5 7.5h11" opacity="0.55" />
    </>
  ),
  // a rectifying curve
  activation: (
    <>
      <path d="M2.25 11.5h5.1L13.75 4" />
      <path d="M2.25 13.5V2.5" opacity="0.4" />
    </>
  ),
  // four cells collapsing into one
  pool: (
    <>
      <rect x="2.25" y="2.25" width="5" height="5" rx="0.75" />
      <rect x="8.75" y="2.25" width="5" height="5" rx="0.75" opacity="0.45" />
      <rect x="2.25" y="8.75" width="5" height="5" rx="0.75" opacity="0.45" />
      <path d="M9.5 11.25h3.5M11.25 9.5v3.5" />
    </>
  ),
  // a grid unrolled into a line
  flatten: (
    <>
      <rect x="2.25" y="2.25" width="4.5" height="4.5" rx="0.75" />
      <path d="M2.25 10.5h11.5" />
      <path d="M4.5 9.5v2M7 9.5v2M9.5 9.5v2M12 9.5v2" opacity="0.6" />
      <path d="M7.5 4.5h2.5l1.5 3.5" opacity="0.5" />
    </>
  ),
  // fully connected fan-out
  linear: (
    <>
      <circle cx="3.75" cy="4.5" r="1.1" />
      <circle cx="3.75" cy="11.5" r="1.1" />
      <circle cx="12.25" cy="8" r="1.1" />
      <path d="M4.85 4.95 11.2 7.6M4.85 11.05 11.2 8.4" opacity="0.7" />
    </>
  ),
  // a grid with cells switched off
  dropout: (
    <>
      <rect x="2.5" y="2.5" width="4.25" height="4.25" rx="0.75" />
      <rect x="9.25" y="9.25" width="4.25" height="4.25" rx="0.75" />
      <path d="M9.25 2.5h4.25v4.25" opacity="0.35" strokeDasharray="1.6 1.6" />
      <path d="M6.75 13.5H2.5V9.25" opacity="0.35" strokeDasharray="1.6 1.6" />
    </>
  ),
  // class logits
  output: (
    <>
      <path d="M3.5 13.25V9.5M8 13.25V4.25M12.5 13.25v-6" />
      <path d="M2.25 13.75h11.5" opacity="0.5" />
    </>
  ),
  // a named enclosure
  group: (
    <>
      <path d="M2.25 5V3.4a1 1 0 0 1 1-1H6l1 1.6h5.75a1 1 0 0 1 1 1V5" />
      <rect x="2.25" y="5" width="11.5" height="8.35" rx="1" />
    </>
  ),
};

export function KindGlyph({ kind, size = 15 }: { kind: string; size?: number }) {
  const path = KIND_GLYPHS[kind];
  if (!path) {
    return (
      <svg viewBox="0 0 16 16" width={size} height={size} fill="none" aria-hidden="true">
        <rect x="2.5" y="2.5" width="11" height="11" rx="1.5" stroke="currentColor" strokeWidth="1.3" />
      </svg>
    );
  }
  return (
    <svg
      viewBox="0 0 16 16"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.3"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {path}
    </svg>
  );
}
