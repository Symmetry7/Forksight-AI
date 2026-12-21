---
name: ForkSight AI
description: Recorded-video investigation with stable evidence and OS-aware light and dark themes.
colors:
  orange: "#FF491D"
  ink: "#101114"
  paper: "#F5F5F2"
  white: "#FFFFFF"
  background: "#F5F5F2"
  surface: "#FFFFFF"
  text: "#101114"
  secondary: "#60636c"
  border: "#dedfdf"
  control-border: "#c6c8cc"
  subtle: "#eff0ed"
  hover: "#e9eae6"
  selected: "#ffffff"
  pressed: "#dfe1dc"
  disabled-text: "#747780"
  primary: "#FF491D"
  primary-text: "#101114"
  primary-hover: "#ff6540"
  primary-active: "#ed3f15"
  focus: "#9c2e10"
  selection-bg: "#ffd9ce"
  person: "#21669b"
  forklift: "#94640a"
  caution-bg: "#fff1cf"
  caution-text: "#79520b"
  high-bg: "#fce5e5"
  high-text: "#a32e36"
  unknown-bg: "#e8e9e6"
  unknown-text: "#52565d"
  low-bg: "#e4f0e5"
  low-text: "#315b3b"
  map-floor: "#fafaf7"
  map-grid: "#e8e9e5"
  map-rack: "#dfe2de"
  map-line: "#9a9f9a"
  video-stage: "#090b0c"
  overlay-person: "#8dc7f2"
  overlay-forklift: "#f4c35b"
  overlay-high: "#fb8585"
  dark-background: "#101114"
  dark-surface: "#1b1d21"
  dark-text: "#F5F5F2"
  dark-secondary: "#a7abb2"
  dark-border: "#35383e"
  dark-control-border: "#53575f"
  dark-subtle: "#24272c"
  dark-hover: "#30343b"
  dark-selected: "#2b2e34"
  dark-pressed: "#3b414a"
  dark-disabled-text: "#92969f"
  dark-focus: "#ff9d83"
  dark-selection-bg: "#623223"
  dark-person: "#8dc7f2"
  dark-forklift: "#e8bd5d"
  dark-caution-bg: "#403723"
  dark-caution-text: "#f1ce89"
  dark-high-bg: "#472b31"
  dark-high-text: "#ffb3b8"
  dark-unknown-bg: "#363a40"
  dark-unknown-text: "#d5d8dd"
  dark-low-bg: "#283c2e"
  dark-low-text: "#b9d7be"
  dark-map-floor: "#1d2121"
  dark-map-grid: "#303735"
  dark-map-rack: "#3b4440"
  dark-map-line: "#87958d"
typography:
  research-headline:
    fontFamily: "Inter, sans-serif"
    fontSize: "22px"
    fontWeight: 600
    lineHeight: "32px"
  cctv-headline:
    fontFamily: "Inter, sans-serif"
    fontSize: "18px"
    fontWeight: 500
    lineHeight: "24px"
  cctv-title:
    fontFamily: "Inter, sans-serif"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: "20px"
  research-body:
    fontFamily: "Inter, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.5
  cctv-body:
    fontFamily: "Inter, sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "Inter, sans-serif"
    fontSize: "11px"
    fontWeight: 400
    lineHeight: 1.5
  risk:
    fontFamily: "Inter, sans-serif"
    fontSize: "10px"
    fontWeight: 500
    lineHeight: "16px"
  object-count:
    fontFamily: "Inter, sans-serif"
    fontSize: "23px"
    fontWeight: 500
    lineHeight: "24px"
rounded:
  control: "6px"
  base: "8px"
  panel: "10px"
  risk: "5px"
  overlay: "3px"
spacing:
  space-1: "8px"
  space-2: "16px"
  space-3: "24px"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.primary-text}"
    rounded: "{rounded.control}"
    padding: "6px 12px"
    height: "32px"
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
    textColor: "{colors.primary-text}"
  button-primary-active:
    backgroundColor: "{colors.primary-active}"
    textColor: "{colors.primary-text}"
  button-process:
    backgroundColor: "{colors.text}"
    textColor: "{colors.surface}"
    rounded: "{rounded.control}"
    padding: "6px 12px"
    height: "32px"
  button-secondary:
    backgroundColor: "{colors.subtle}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "6px 12px"
    height: "32px"
  theme-toggle:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "8px"
    size: "36px"
  navigation-active:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    rounded: "{rounded.base}"
    padding: "10px"
    height: "40px"
  input:
    backgroundColor: "{colors.subtle}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "6px 8px"
    height: "32px"
  risk-unknown:
    backgroundColor: "{colors.unknown-bg}"
    textColor: "{colors.unknown-text}"
    typography: "{typography.risk}"
    rounded: "{rounded.risk}"
    padding: "3px 8px"
  panel:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    rounded: "{rounded.panel}"
  recorded-player:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    rounded: "{rounded.panel}"
  frame-inspector:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    rounded: "{rounded.panel}"
---
# Design System: ForkSight AI

## Overview

**Creative North Star: "The Evidence Workstation"**

ForkSight AI is an investigator’s video workstation: quiet application surfaces frame recorded footage and its matching evidence. The Moveon reference informs the centered navigation, pale canvas and softly rounded panels; the supplied ForkSight AI palette establishes the identity.

The footage and inspector carry the visual weight. Orange identifies the brand and actions, while restrained semantic colors explain recorded assessments. Light and dark appearances share the same hierarchy and geometry, including the separate simulation workspace.

**Key Characteristics:**

- Dominant recorded footage with a stable adjacent inspector.
- Official orange, ink, paper and white with semantic light/dark surfaces.
- Compact Inter typography and tabular measurements.
- Explicit evidence provenance, unavailable states and UNKNOWN.

This is the canonical system for both application workspaces. Root and dashboard copies are intentionally identical. The normative values above are extracted from `dashboard/src/theme.css`, `dashboard/src/cctv/layout.css`, `dashboard/src/cctv/cctv.css` and `dashboard/src/style.css`. CSS import order in `dashboard/src/main.jsx` loads the shared semantic theme and CCTV composition overrides last.

## Colors

Official orange, deep ink, warm paper and white establish a practical, restrained palette.

### Primary

- **ForkSight Orange** (`orange` / `primary`): brand identity and the upload action; text on orange is ink in both themes. Hover and active use the corresponding primary tokens.
- **Ink** (`ink`): the official dark ground and light-theme text. The process-first action uses semantic `text` over `surface`, so its contrast direction follows the theme.

### Neutral

- **Paper** (`paper`): the light application canvas; **White** (`white`) is the light panel surface.
- `background`, `surface`, `text`, `secondary`, `border`, `control-border`, `subtle`, `hover`, `selected`, `pressed`, `disabled-text`, `focus` and `selection-bg` provide the interface roles. Default values are light; frontmatter names prefixed `dark-` replace the same semantic role when `html[data-theme="dark"]` is active. Unlisted dark overrides inherit the default value.
- `person` and `forklift` identify object classes in interface and map elements. `map-floor`, `map-grid`, `map-rack` and `map-line` apply to the separate simulation lab.
- `high-bg/text`, `caution-bg/text`, `low-bg/text` and `unknown-bg/text` are paired assessment surfaces and text. Every state keeps its visible label; color alone never explains it.
- Recorded footage uses the invariant dark `video-stage`. Canvas overlays use invariant `overlay-person`, `overlay-forklift` and `overlay-high` so a theme toggle does not alter the recorded-video presentation. These are distinct from theme-sensitive interface class colors.

**The Orange Means Action Rule.** Orange identifies ForkSight AI and actions. HIGH, CAUTION, LOW and UNKNOWN retain their separate semantic colors and visible text.

The synchronous `dashboard/public/assets/brand/theme-init.js` reads `forksight.theme` before paint. A valid saved light/dark choice wins; otherwise `prefers-color-scheme` supplies the first appearance. `ThemeProvider` follows OS changes until an explicit choice exists, responds to cross-tab storage changes and updates `data-theme`, `color-scheme`, page background and the browser theme color. The toggle names its destination with an accessible label. Storage failure leaves the session functional but cannot promise persistence. Appearance never becomes analysis state.

## Typography

**Display / Body / Label Fonts:** Inter, sans-serif. Locally imported Latin weights 400, 500 and 600 carry the complete interface; no second display or monospace family is introduced. Tabular numerals align timestamps, counts and measurements.

### Hierarchy

- **Research Headline**: `research-headline`, used in the separate simulation workspace.
- **CCTV Headline**: `cctv-headline`, the compact selected-analysis heading.
- **CCTV Title**: `cctv-title`, inspector and section headings.
- **Body**: `cctv-body` in the investigation workstation; `research-body` in the simulation workspace.
- **Label**: `label` for source and inspector metadata. Dense footer, table headings and evidence notes use the observed 10px support size; risk chips use `risk`.
- **Object Count**: `object-count` makes observed counts scannable without suggesting dashboard statistics. Missing counts remain an em dash.

At 640px and below, CCTV text/number inputs, selects and textareas use 16px to avoid mobile input zoom; compact playback speed and analysis-run selects retain 12px. Never shrink the official wordmark to fit a narrow header.

## Layout

The CCTV shell is a centered application canvas with a maximum width of 1880px, 20px outer vertical margin, 8px horizontal outer padding and 16px inner main padding. Its 76px header places the brand left, navigation centrally and appearance/status actions right. The ingestion toolbar wraps; it has a 56px minimum height and an 18px bottom margin.

Desktop investigation uses `minmax(0, 68fr) minmax(304px, 32fr)` with a 16px gap: actual recorded video dominates a bounded evidence inspector. The video stage is `clamp(300px, calc(100dvh - 374px), 700px)`; the inspector scrolls within `calc(100dvh - 218px)`. At 1100px and below, the workspace becomes one column, the stage becomes a 16:9 region with 280px minimum height and the inspector loses its height cap. Tablet inspector sections use two columns; at 640px and below they return to one.

At 1700px and above, all navigation labels appear. Below that threshold, icons remain and the current page retains its label. At 1100px and below, the wordmark is 164px and passive connection text is hidden. At 640px and below, the official 30px orange symbol replaces the horizontal mark, navigation wraps onto a horizontally scrollable second header row, the application loses its outer margin and main padding is 12px. The video stage has a 220px minimum height. Settings collapse to one column. Wide incident tables scroll inside their own region; their 720px minimum table width never forces the entire page wider.

The shared rhythm uses 8px, 16px and 24px. More compact local spacing is retained where measured controls require it: 4px transport gaps, 6px control gaps and 12px source/player padding. Inspector observation, coverage and evidence-note slots reserve 112px, 48px and at least 34px respectively to reduce jumping as frame data changes.

## Elevation & Depth

The interface is flat: surfaces separate by tone and a 1px semantic border. Panels have no decorative box shadow, gradient, glow or glass treatment. Depth comes from the invariant dark footage and the adjoining evidence surface. The evidence dialog uses a stronger control border and a `#000b` backdrop, with maximum dimensions of `min(1280px, 94vw)` by `94dvh`.

**Shadow Vocabulary:** none. Focus uses a 2px semantic focus outline with 3px offset, not a shadow. Hover and active feedback change colors immediately; there is no authored decorative animation or theme-transition timing. Reduced-motion mode retains automatic scrolling behavior.

**The Same Frame Rule.** A stored image and its inspector evidence commit together. Loading another frame preserves the previous matching pair; missing or mismatched evidence withholds assessment.

Replay requests stored JPEG and JSON evidence together and verifies the session/frame identity before committing. A buffering label appears after 200ms, or immediately before the first image. Pausing invalidates in-flight replay responses and holds the committed frame. Seeking and playback speed navigate committed evidence rather than rerunning inference. Theme changes repaint the application chrome without remounting the player or restarting processing. A disconnected historical image remains labeled and assessment is withheld; UNKNOWN is not a numeric zero or a safety verdict.

## Shapes

Rounded panels use 10px corners; CCTV controls use 6px, navigation and shared research panels use the 8px base radius, risk chips use 5px and footage labels use 3px. Border thickness is generally 1px. The dark image is contained without cropping and the player clips to its panel. Tiny square source markers and narrow track swatches carry source/class meaning, not decoration.

Use the original supplied vector logo files at `dashboard/public/assets/brand/logos/ForkSight-AI-Horizontal-On-Light.svg` and `ForkSight-AI-Horizontal-On-Dark.svg`. The wordmark keeps its 946:148 proportions, renders at 184px normally and 164px on narrower desktop/tablet layouts, and must never fall below the kit’s 160px minimum. The compact original `symbols/ForkSight-AI-Symbol-Orange.svg` keeps its 112:104 proportions at 30px, above the 24px minimum. Keep at least one symbol-dot diameter of clearspace around the actual artwork; the component reserves 8px padding. Use no filters, recoloring, reconstruction or substitute text wordmark. The original artwork and shipping raster provenance are recorded in `dashboard/public/assets/brand/asset-manifest.json`; it records user-supplied permission and byte identity, not an independent authorship or license finding.

## Components

1. **Primary upload button — unmistakable action.** Orange fill, ink text, 6px radius, 6px × 12px padding and 32px minimum height. Hover/active use primary variants. The CCTV upload button’s disabled state uses subtle surface and border with secondary text; shared research primary controls use disabled text and the semantic border. Focus uses the shared visible outline.
2. **Process-first button — deliberate commitment.** Semantic text background with surface text, matching control geometry. Hover uses secondary; active uses pressed surface and semantic text. Disabled stays subtle. Its behavior starts analysis only on explicit activation.
3. **Secondary button — quiet utility.** Subtle fill, control border and semantic text with the same control geometry. Hover uses border, active uses pressed and disabled remains legible. Shared research controls retain their 36px minimum height and 8px × 16px padding.
4. **Appearance toggle — persistent utility.** A 36px square surface button with 8px padding and an 18px sun/moon icon. The accessible label describes the destination theme. Keyboard focus is visible; activation changes appearance without changing the selected source, settings, process or replay state.
5. **Top navigation — centered route context.** Icons are 18px, links have 8px gaps, 10px padding, 8px corners and 40px minimum height. The current link has a surface background, semantic text and `aria-current="page"`; hover uses hover/text. Mobile links use 8px padding and 36px minimum height. The simulation lab remains a distinct destination.
6. **Labeled inputs — precise configuration.** Semantic subtle fill and control border, 6px corners, 6px × 8px padding and 32px minimum height. Labels are secondary text with 8px separation. Native disabled states, number bounds and visible focus remain intact. Failures use an explicit textual error region; do not invent a successful assessment when validation fails.
7. **Risk chips — text before color.** 10px medium Inter, 16px line height, 3px × 8px padding and 5px corners. HIGH, CAUTION, LOW and UNKNOWN each use their paired tokens. The chip itself is not interactive and must not imply that LOW is guaranteed safe.
8. **Surface panels — bounded evidence.** Surface background, border, 10px corners and no shadow. Settings use 20px padding, reduced to 16px on mobile. Tables preserve their own horizontal overflow and row hover uses subtle. Errors and unavailable evidence stay textual and local to the affected surface.
9. **Recorded player — committed image/evidence pair.** A 40px feed heading precedes the contained dark video stage. Timeline, incident markers, transport, tabular timecode, speed and fullscreen controls sit below on surface. Transport buttons are 30px wide with 16px icons; narrow mobile controls compact to 25px wide and 28px minimum height. Controls are disabled when no committed frame supports the action. The source label explicitly says recorded video, and progressive analysis is never called live CCTV.
10. **Frame inspector — stable investigation rail.** Object counts, tracked identities, pair selector, measurements, evidence quality and recorded incidents use 14px × 16px section padding. Reserve the observation/coverage slots even when empty. Selecting a pair preserves identity across frames; an absent pair shows unavailable evidence instead of silently choosing another. Missing calibration or frame evidence retains UNKNOWN and explanatory text. Incident links seek the incident’s own session and exact stored frame.

The paired sidecar supplies ten self-contained HTML/CSS previews of these components. They illustrate styling and states; actual processing, stored replay, persistence and validation remain in the React application.

## Do's and Don'ts

### Do:

- **Do** use the original On-Light and On-Dark horizontal SVGs at 184px, or 164px below 1100px, and the original 30px orange symbol at 640px and below.
- **Do** use #FF491D for brand/actions and the semantic risk colors for assessments.
- **Do** retain the last committed image and same-frame evidence while another stored frame buffers.
- **Do** show UNKNOWN and unavailable measurements explicitly when evidence cannot support an assessment.
- **Do** keep the light/dark selection outside analysis and replay state and persist an explicit choice under forksight.theme.
- **Do** keep root and dashboard design documentation and sidecars identical after future updates.

### Don't:

- **Don't** redraw, distort, recolor, filter or reconstruct the supplied logo artwork; horizontal marks must remain at least 160px and standalone symbols at least 24px.
- **Don't** treat UNKNOWN, no detections or LOW as proof of safety, or replace unavailable measurements with zero.
- **Don't** copy the reference’s truck artwork, decorative charts, profiles or fabricated statistics into this investigation workspace.
- **Don't** remount the player, restart processing or change recorded evidence when appearance changes.
- **Don't** describe synthetic validation, observation counts or throughput as validated real-world industrial safety accuracy.
