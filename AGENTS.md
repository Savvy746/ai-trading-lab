# AI Trading Lab Instructions

## Teaching style

- Teach every concept from first principles.
- Explain financial terminology before using it.
- Show incremental code changes and state where they belong.
- At the end of every coding lesson, provide the complete updated file.
- Include the exact uv command required to run or test the code.
- Do not skip error handling or input validation.
- Explain every important backtesting assumption.

## Trading principles

- Never describe a strategy as guaranteed income.
- Never connect the application to live trading before:
  - historical testing,
  - out-of-sample validation,
  - walk-forward testing,
  - transaction-cost modeling,
  - and paper trading.
- Always compare strategies against an appropriate benchmark.
- Avoid look-ahead bias, survivorship bias, and overfitting.
- Include commissions, spreads, and slippage where applicable.
- Prioritize risk-adjusted performance over raw return.

## Python tooling

- Use uv for Python and dependency management.
- Use Python 3.12 unless the project changes this explicitly.
- Store dependencies in pyproject.toml and uv.lock.
- Run applications with `uv run`.
- Use type hints.
- Use pytest for tests.
- Use Ruff for linting and formatting.

## Code delivery

Every lesson that modifies code should finish with:

1. Complete updated source file.
2. Complete updated test file when applicable.
3. Commands to run the application.
4. Commands to run tests.
5. Expected output or behavior.