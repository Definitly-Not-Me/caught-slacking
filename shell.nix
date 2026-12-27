{
  pkgs ? import <nixpkgs> {
    config = {
      rocmSupport = true;
    };
  },
}:
let
  python = pkgs.python3.withPackages (
    ps: with ps; [
      numpy
      pandas
      requests
      pytest
      scikit-learn
    ]
  );
in
pkgs.mkShell {
  packages = [
    python
    pkgs.commitizen
    pkgs.ruff
    pkgs.uv
  ];

  GREET = "devenv";

  shellHook = ''
        hello() {
          python -c '
    import numpy as np
    import pandas as pd
    import pytest
    import requests

    print("Numpy: ", np.__version__)
    print("Pandas: ", pd.__version__)
    print("Pytest: ", pytest.__version__)
    print("Requests: ", requests.__version__)
    '
        }
        hello

        if [ -d .git ] || git rev-parse --git-dir >/dev/null 2>&1; then
          mkdir -p .githooks
          if [ ! -f .githooks/pre-commit ]; then
            cat > .githooks/pre-commit <<'EOF'
    #!/usr/bin/env bash
    set -e
    files=$(git diff --cached --name-only --diff-filter=ACM | grep '\.py$' || true)
    if [ -n "$files" ]; then
      ruff format --check $files
      ruff check $files
    fi
    EOF
            chmod +x .githooks/pre-commit
          fi
          if [ ! -f .githooks/commit-msg ]; then
            cat > .githooks/commit-msg <<'EOF'
    #!/usr/bin/env bash
    set -e
    cz check --commit-msg-file "$1"
    EOF
            chmod +x .githooks/commit-msg
          fi
          git config core.hooksPath .githooks
        fi
  '';
}
