# Performance report

Measured locally (Chromium 156, local static server, 1440×900, cold cache, before scrolling):

| Page | Requests | Transferred | First contentful paint | DOMContentLoaded |
|---|---|---|---|---|
| index.html | 18 | 713 KiB | 380 ms | 258 ms |
| lab.html | 19 | 515 KiB | 192 ms | 171 ms |
| results.html | 11 | 338 KiB | 148 ms | 124 ms |
| proofs.html | 9 | 285 KiB | 108 ms | 88 ms |

Budget: JavaScript 200 KiB in total (uncompressed, unminified, 17 modules, each loaded only when its section approaches the viewport);
CSS 40 KiB; fonts four WOFF2 subsets; KaTeX CSS + fonts 1.6 MiB on disk, of which a page loads only the faces it uses.
`index.html` is 191 KiB because KaTeX's HTML+MathML is prerendered at build time, which removes client-side math work entirely.

Heavy assets are deferred: studio frames (25 MiB in total, 50 frames × 5 layers per clip) start loading only when the studio mounts,
current frame first; the explorer data (0.9 MiB) loads with the explorer; paper figures use `loading="lazy"`.

Rendering: simulations advance with timers and stop when off-screen (IntersectionObserver) or paused; reduced motion starts them
paused; the heaviest step (BFECC with limiter on 128², plus two 2-D FFTs per operator for the metrics) takes a few milliseconds. The
null-space eigen-decomposition (64×64 Jacobi) runs only when its parameters change.

Not done: Lighthouse scoring, minification and image CDNs (GitHub Pages serves gzip); WebAssembly/Web Workers were unnecessary at these sizes.
