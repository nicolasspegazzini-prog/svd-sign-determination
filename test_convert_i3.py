"""I3 regression test for convert._sup_is_citation: superscripts after ')' ."""
import re
from convert import inline

def cites(s):
    return re.findall(r'\\cite\{([^}]*)\}', inline(s))

cases = {
    # exponents -- must produce NO citation
    "h(x) line":   ("h(**x**) = Σ<sub>j</sub> (x<sub>j+1</sub> − x<sub>j</sub>)<sup>2</sup> / 2 Σ<sub>j</sub> (x<sub>j</sub> − x̄)<sup>2</sup>,", []),
    "S3 caption":  ("Var<sub>i</sub> = Σ<sub>j=1</sub><sup>3</sup> σ<sup>2</sup> (s<sub>j</sub><sup>2</sup> + s<sub>4</sub><sup>2</sup>) (s<sub>4</sub><sup>2</sup> − s<sub>j</sub><sup>2</sup>)<sup>−2</sup> v<sub>ji</sub><sup>2</sup> + (σ<sup>2</sup>/s<sub>4</sub><sup>2</sup>)(1 − Σ<sub>j=1</sub><sup>4</sup> v<sub>ji</sub><sup>2</sup>).", []),
    "S3 caption, positive integer exponent after math paren": ("(s<sub>4</sub> − s<sub>j</sub>)<sup>2</sup>", []),
    "greek in paren": ("(σ/s)<sup>2</sup>", []),
    "norm":          ("‖**E**‖<sub>2</sub><sup>2</sup>", []),
    # citations -- must survive
    "after period":  ("as shown previously.<sup>14</sup>", ["r14"]),
    "after prose paren": ("(see the erratum)<sup>21</sup>", ["r21"]),
    "after word":    ("Bro, Acar and Kolda<sup>6,7</sup>", ["r6,r7"]),
    "after bracket": ("in [x]<sup>3</sup>", ["r3"]),
}
fail = 0
for name, (src, want) in cases.items():
    got = cites(src)
    ok = got == want
    fail += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name:55s} cites={got}")

# URL handling: verbatim inside \url{}, no escaping, no citation, trailing punctuation left outside
url_cases = {
    "bare url": ("see https://se.mathworks.com/matlabcentral/fileexchange/22118-sign-correction-in-svd-and-pca",
                 r"\url{https://se.mathworks.com/matlabcentral/fileexchange/22118-sign-correction-in-svd-and-pca}"),
    "url with underscore and percent": ("at https://scikit-learn.org/stable/whats_new/v1.5.html (accessed 2 September 2026).",
                 r"\url{https://scikit-learn.org/stable/whats_new/v1.5.html} (accessed 2 September 2026)."),
}
for name, (src, want) in url_cases.items():
    got = inline(src); ok = want in got and "\\_" not in got.split("\\url")[1].split("}")[0]
    print(f"{'PASS' if ok else 'FAIL'}  {name:55s} {got}")
    if not ok: raise SystemExit(1)
print("ALL PASS" if not fail else f"{fail} FAILURES")
raise SystemExit(fail)
