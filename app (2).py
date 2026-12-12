from flask import Flask, render_template, request, jsonify
import random
import math
import time

app = Flask(__name__)

# Numerical tolerance: anything smaller is treated as effectively zero.
EPS = 1e-12


# =====================================================================
# VALIDATION HELPERS
# =====================================================================

def _determinant(A):
    """Determinant via LU with partial pivoting (O(n^3))."""
    n = len(A)
    M = [row[:] for row in A]
    det = 1.0
    for i in range(n):
        pivot_row = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[pivot_row][i]) < EPS:
            return 0.0
        if pivot_row != i:
            M[i], M[pivot_row] = M[pivot_row], M[i]
            det = -det
        det *= M[i][i]
        for k in range(i + 1, n):
            factor = M[k][i] / M[i][i]
            for j in range(i, n):
                M[k][j] -= factor * M[i][j]
    return det


def is_singular(A):
    return abs(_determinant(A)) < EPS


def has_zero_diagonal(A):
    return any(abs(A[i][i]) < EPS for i in range(len(A)))


def is_diagonally_dominant(A):
    n = len(A)
    for i in range(n):
        diag = abs(A[i][i])
        off = sum(abs(A[i][j]) for j in range(n) if j != i)
        if diag < off:
            return False
    return True


def _safe_div(num, den):
    if abs(den) < EPS:
        raise ZeroDivisionError("Division by near-zero value")
    return num / den


def _build_response(status, message, solution=None, execution_time=0.0,
                    error_norm=None, extra=None):
    payload = {
        "status": status,
        "message": message,
        "solution": solution,
        "execution_time": execution_time,
        "error_norm": error_norm,
    }
    if extra:
        payload.update(extra)
    return payload


# =====================================================================
# SOLVERS
# =====================================================================

def gauss_jordan(A, B):
    start = time.perf_counter()
    if is_singular(A):
        return _build_response("error",
            "The matrix is singular. The system has no unique solution.",
            execution_time=(time.perf_counter() - start) * 1000)

    n = len(B)
    aug = [[float(A[i][j]) for j in range(n)] + [float(B[i])] for i in range(n)]

    for i in range(n):
        pivot_row = max(range(i, n), key=lambda r: abs(aug[r][i]))
        if abs(aug[pivot_row][i]) < EPS:
            return _build_response("error",
                "Zero pivot encountered after row-swap attempts. Cannot proceed.",
                execution_time=(time.perf_counter() - start) * 1000)
        if pivot_row != i:
            aug[i], aug[pivot_row] = aug[pivot_row], aug[i]

        pivot = aug[i][i]
        for j in range(n + 1):
            aug[i][j] = _safe_div(aug[i][j], pivot)
        for k in range(n):
            if k != i:
                factor = aug[k][i]
                for j in range(n + 1):
                    aug[k][j] -= factor * aug[i][j]

    x = [aug[i][n] for i in range(n)]
    elapsed = (time.perf_counter() - start) * 1000
    return _build_response("success", "Solved with Gauss-Jordan elimination.",
                           solution=x, execution_time=elapsed,
                           error_norm=compute_error(A, x, B))


def lu_decomposition(A, B):
    start = time.perf_counter()
    if is_singular(A):
        return _build_response("error",
            "The matrix is singular. The system has no unique solution.",
            execution_time=(time.perf_counter() - start) * 1000)

    n = len(B)
    M = [row[:] for row in A]
    b = list(B)
    L = [[0.0] * n for _ in range(n)]
    U = [[0.0] * n for _ in range(n)]

    for i in range(n):
        pivot_row = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[pivot_row][i]) < EPS:
            return _build_response("error",
                "Zero pivot in LU decomposition after row-swap. Cannot proceed.",
                execution_time=(time.perf_counter() - start) * 1000)
        if pivot_row != i:
            M[i], M[pivot_row] = M[pivot_row], M[i]
            b[i], b[pivot_row] = b[pivot_row], b[i]
            L[i], L[pivot_row] = L[pivot_row], L[i]

        for j in range(i, n):
            U[i][j] = M[i][j] - sum(L[i][k] * U[k][j] for k in range(i))
        L[i][i] = 1.0
        for j in range(i + 1, n):
            num = M[j][i] - sum(L[j][k] * U[k][i] for k in range(i))
            L[j][i] = _safe_div(num, U[i][i])

    y = [0.0] * n
    for i in range(n):
        y[i] = b[i] - sum(L[i][j] * y[j] for j in range(i))

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = _safe_div(y[i] - s, U[i][i])

    elapsed = (time.perf_counter() - start) * 1000
    return _build_response("success", "Solved with LU decomposition.",
                           solution=x, execution_time=elapsed,
                           error_norm=compute_error(A, x, B))


def jacobi(A, B, tol=1e-10, max_iter=1000):
    """Jacobi iterative method with MSE stopping criterion."""
    start = time.perf_counter()

    if is_singular(A):
        return _build_response("error",
            "The matrix is singular. The system has no unique solution.",
            execution_time=(time.perf_counter() - start) * 1000)

    if has_zero_diagonal(A):
        return _build_response("error",
            "Zero diagonal element detected. Iterative methods cannot proceed.",
            execution_time=(time.perf_counter() - start) * 1000)

    n = len(B)
    x = [0.0] * n
    x_new = [0.0] * n
    convergence = []
    mse = float('inf')

    for iteration in range(max_iter):
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new[i] = _safe_div(B[i] - s, A[i][i])

        # Mean Squared Error stopping criterion
        mse = sum((x_new[i] - x[i]) ** 2 for i in range(n)) / n
        convergence.append(mse)
        x = list(x_new)

        if mse < tol:
            elapsed = (time.perf_counter() - start) * 1000
            status = "success" if is_diagonally_dominant(A) else "warning"
            msg = f"Converged in {iteration + 1} iterations (MSE < tol)."
            if status == "warning":
                msg += " Warning: matrix is not diagonally dominant."
            return _build_response(status, msg, solution=x,
                execution_time=elapsed, error_norm=compute_error(A, x, B),
                extra={"convergence": convergence,
                       "iterations": iteration + 1, "mse": mse})

    elapsed = (time.perf_counter() - start) * 1000
    return _build_response("warning",
        "Max iterations reached without convergence. "
        "Matrix may not be diagonally dominant.",
        solution=x, execution_time=elapsed,
        error_norm=compute_error(A, x, B),
        extra={"convergence": convergence, "iterations": max_iter, "mse": mse})


def gauss_seidel(A, B, tol=1e-10, max_iter=1000):
    """Gauss-Seidel iterative method with MSE stopping criterion."""
    start = time.perf_counter()

    if is_singular(A):
        return _build_response("error",
            "The matrix is singular. The system has no unique solution.",
            execution_time=(time.perf_counter() - start) * 1000)

    if has_zero_diagonal(A):
        return _build_response("error",
            "Zero diagonal element detected. Iterative methods cannot proceed.",
            execution_time=(time.perf_counter() - start) * 1000)

    n = len(B)
    x = [0.0] * n
    convergence = []
    mse = float('inf')

    for iteration in range(max_iter):
        x_old = list(x)
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x[i] = _safe_div(B[i] - s, A[i][i])

        mse = sum((x[i] - x_old[i]) ** 2 for i in range(n)) / n
        convergence.append(mse)

        if mse < tol:
            elapsed = (time.perf_counter() - start) * 1000
            status = "success" if is_diagonally_dominant(A) else "warning"
            msg = f"Converged in {iteration + 1} iterations (MSE < tol)."
            if status == "warning":
                msg += " Warning: matrix is not diagonally dominant."
            return _build_response(status, msg, solution=list(x),
                execution_time=elapsed, error_norm=compute_error(A, x, B),
                extra={"convergence": convergence,
                       "iterations": iteration + 1, "mse": mse})

    elapsed = (time.perf_counter() - start) * 1000
    return _build_response("warning",
        "Max iterations reached without convergence. "
        "Matrix may not be diagonally dominant.",
        solution=list(x), execution_time=elapsed,
        error_norm=compute_error(A, x, B),
        extra={"convergence": convergence, "iterations": max_iter, "mse": mse})


def compute_error(A, x, B):
    n = len(B)
    norm = 0.0
    for i in range(n):
        ax = sum(A[i][j] * x[j] for j in range(n))
        norm += (ax - B[i]) ** 2
    return math.sqrt(norm)


# =====================================================================
# ROUTES
# =====================================================================

@app.route('/')
def index():
    return render_template('index (2).html')


@app.route('/random', methods=['POST'])
def random_matrix():
    data = request.get_json()
    n = int(data.get('n', 3))
    A = [[random.randint(-10, 10) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        row_sum = sum(abs(A[i][j]) for j in range(n) if j != i)
        A[i][i] = row_sum + 1 + random.randint(0, 4)
    B = [random.randint(-10, 10) for _ in range(n)]
    return jsonify({'A': A, 'B': B})


@app.route('/solve', methods=['POST'])
def solve():
    data = request.get_json()
    A = [[float(v) for v in row] for row in data['A']]
    B = [float(v) for v in data['B']]
    methods = data.get('methods',
        ['Gauss-Jordan', 'LU Decomposition', 'Jacobi', 'Gauss-Seidel'])
    tol = float(data.get('tolerance', 1e-10))
    max_iter = int(data.get('max_iterations', 1000))

    global_warnings = []
    if is_singular(A):
        return jsonify({
            "status": "error",
            "message": "The matrix is singular. The system has no unique solution.",
            "results": []
        })

    iterative_selected = any(m in ('Jacobi', 'Gauss-Seidel') for m in methods)
    if iterative_selected and not is_diagonally_dominant(A):
        global_warnings.append(
            "Matrix is not diagonally dominant. Iterative methods may not converge.")

    results = []
    for method in methods:
        try:
            if method == 'Gauss-Jordan':
                res = gauss_jordan(A, B)
            elif method == 'LU Decomposition':
                res = lu_decomposition(A, B)
            elif method == 'Jacobi':
                res = jacobi(A, B, tol=tol, max_iter=max_iter)
            elif method == 'Gauss-Seidel':
                res = gauss_seidel(A, B, tol=tol, max_iter=max_iter)
            else:
                continue
        except Exception as e:
            res = _build_response("error", f"Unexpected error: {e}")

        res['method'] = method
        res['type'] = 'direct' if method in ('Gauss-Jordan', 'LU Decomposition') \
                                else 'iterative'
        results.append(res)

    overall = "success"
    if any(r['status'] == 'error' for r in results):
        overall = "warning"
    if global_warnings and overall == "success":
        overall = "warning"

    return jsonify({
        "status": overall,
        "message": " ".join(global_warnings) if global_warnings else "Computation finished.",
        "warnings": global_warnings,
        "results": results
    })


if __name__ == '__main__':
    app.run(debug=True)