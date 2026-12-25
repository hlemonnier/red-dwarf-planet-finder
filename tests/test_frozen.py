"""The search code was frozen before the final test. The files in src/ were only reformatted since: same syntax tree."""

import ast, hashlib, pathlib
import pytest

FROZEN = pathlib.Path(__file__).parents[1] / "docs" / "frozen"
SUMS = [line.split() for line in (FROZEN / "SHA256SUMS").read_text().splitlines()]


@pytest.mark.parametrize("digest,name", SUMS, ids=[n for _, n in SUMS])
def test_same_code(digest, name):
    old = (FROZEN / name).read_bytes()
    new = (FROZEN.parents[1] / "src" / name).read_bytes()
    assert hashlib.sha256(old).hexdigest() == digest
    assert ast.dump(ast.parse(old)) == ast.dump(ast.parse(new))
