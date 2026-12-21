"""Patch marimo-book's MathJax bootstrap to avoid a typeset race.

marimo-book 0.1.48 ships ``assets/mathjax.js`` with two defects:

1. It calls ``MathJax.typesetPromise()`` from a ``DOMContentLoaded`` handler
   in addition to MathJax's own initial typeset. The second call runs
   ``document.reset()`` while the first render is still in flight, which
   leaves the leading ``<span class="arithmatex">`` formulas on a page as raw
   ``\\(...\\)`` text (for example ``\\(G = (V, E)\\)`` in chapter 04a).
2. It is emitted after the MathJax library script, so its ``window.MathJax``
   configuration never takes effect.

This script replaces the installed asset with a version that lets MathJax
typeset the initial page itself and only re-typesets on Material's
instant-nav ``document$`` swaps. The marimo-book preprocessor copies the
asset into ``_site_src/docs/javascripts/mathjax.js`` on every build, so the
patch takes effect for ``build`` and ``serve`` alike.

Run after ``uv sync`` (and after rebuilding the virtual environment)::

    uv run python scripts/patch_marimo_book.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

MARKER = "marimo-book mathjax bootstrap patch"

PATCHED_JS = r"""// marimo-book mathjax bootstrap patch (scripts/patch_marimo_book.py).
//
// The MathJax library loads before this file and typesets the initial page
// itself once the DOM is ready (startup.pageReady -> typesetPromise).
// Calling typesetPromise() again at DOMContentLoaded races with that
// in-flight pass: typesetPromise() resets the document and re-renders
// without waiting for the previous render, which leaves the leading
// arithmatex spans as raw \(...\) text. Only Material's instant-nav page
// swaps need an explicit re-typeset: document$ fires once for the initial
// load (already handled by MathJax) and once per swap.
if (typeof document$ !== "undefined" && document$.subscribe && !window.__marimoBookMathJax) {
  window.__marimoBookMathJax = true;
  let chain = Promise.resolve();
  let initial = true;
  document$.subscribe(function () {
    if (initial) {
      initial = false;
      return;
    }
    chain = chain.then(function () {
      if (window.MathJax && MathJax.typesetPromise) {
        return MathJax.typesetPromise();
      }
    });
  });
}
"""


def main() -> int:
    """Replace the installed marimo-book MathJax asset when it is unpatched."""
    spec = importlib.util.find_spec("marimo_book")
    if spec is None or spec.origin is None:
        print("marimo_book is not installed; run `uv sync` first.", file=sys.stderr)
        return 1

    asset = Path(spec.origin).parent / "assets" / "mathjax.js"
    if not asset.exists():
        print(f"Asset not found: {asset}", file=sys.stderr)
        return 1

    current = asset.read_text(encoding="utf-8")
    if MARKER in current:
        print(f"Already patched: {asset}")
        return 0

    # Behaviour-based signature of the broken bootstrap: an extra
    # typesetPromise() driven by DOMContentLoaded.
    if "DOMContentLoaded" not in current or "typesetMath" not in current:
        print(
            f"Unexpected mathjax.js at {asset}; upstream changed it, leaving untouched.",
            file=sys.stderr,
        )
        return 0

    asset.write_text(PATCHED_JS, encoding="utf-8")
    print(f"Patched: {asset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
