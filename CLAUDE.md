# CLAUDE.md - AI Assistant Guide for tinygrad

This document provides essential information for AI assistants working with the tinygrad codebase.

## Project Overview

tinygrad is a minimalist deep learning framework (<5000 lines of code) that sits between PyTorch and micrograd. It aims to be the easiest framework to add new accelerators to, supporting both inference and training. The philosophy is "if XLA is CISC, tinygrad is RISC."

**Key Principle**: Code quality is paramount. If contributing to `tinygrad/`, the code should be among the highest quality you've written. Readability over performance, low line count as a proxy for readability, but no code golf.

## Repository Structure

```
tinygrad/
├── tinygrad/              # Core library (<5000 lines enforced by CI)
│   ├── tensor.py          # User-facing Tensor API and autograd
│   ├── lazy.py            # LazyBuffer, computation graph, device management
│   ├── ops.py             # Operation definitions (UnaryOps, BinaryOps, etc.)
│   ├── mlops.py           # Backward pass implementations (gradients)
│   ├── helpers.py         # Utilities, DType system, debugging
│   ├── graph.py           # Computation graph visualization
│   ├── state.py           # Model serialization (safetensors format)
│   ├── jit.py             # JIT compilation for GPU kernels
│   ├── codegen/           # Code generation backends
│   │   ├── linearizer.py  # Core kernel linearization
│   │   ├── cstyle.py      # C-style code generation
│   │   ├── llvmir.py      # LLVM IR generation
│   │   └── assembly_*.py  # Architecture-specific assembly
│   ├── runtime/           # Device implementations
│   │   ├── lib.py         # Base RawBuffer classes
│   │   └── ops_*.py       # Backend-specific ops (cpu, gpu, cuda, metal, etc.)
│   ├── shape/             # Shape tracking
│   │   ├── shapetracker.py # Zero-copy movement ops tracking
│   │   └── symbolic.py    # Symbolic math for shape optimization
│   └── nn/                # Neural network modules
│       ├── __init__.py    # Linear, Conv2d, BatchNorm2d, etc.
│       └── optim.py       # Optimizers (SGD, Adam, etc.)
├── test/                  # Test suite
│   ├── test_ops.py        # Comprehensive ops tests vs PyTorch
│   ├── test_nn.py         # NN module tests
│   ├── unit/              # Unit tests
│   ├── models/            # Model tests (MNIST, EfficientNet)
│   └── external/          # Benchmarks and specialized tests
├── examples/              # Example models (LLaMA, Stable Diffusion, YOLO, etc.)
├── extra/                 # Additional utilities
│   ├── datasets/          # Dataset loaders
│   ├── onnx.py            # ONNX import support
│   └── training.py        # Training utilities
├── models/                # Pre-built model implementations
├── docs/                  # Documentation
└── openpilot/             # OpenPilot integration
```

## Core Architecture

### Data Flow Pipeline
```
User Code → Tensor → LazyBuffer → LazyOp → Linearizer → Device Code → RawBuffer
```

### Key Components

1. **Tensor** (`tensor.py`): User-facing API wrapping LazyBuffer
   - Supports autograd with computation graph tracking
   - Key attributes: `lazydata`, `grad`, `requires_grad`, `_ctx`

2. **LazyBuffer** (`lazy.py`): Lazy evaluation engine
   - Represents unevaluated computations as a DAG
   - Uses ShapeTracker for zero-copy movement operations

3. **Operations** (`ops.py`): Five operation types
   - `UnaryOps`: EXP2, LOG2, CAST, SIN, SQRT, RECIP
   - `BinaryOps`: ADD, SUB, MUL, DIV, CMPEQ, MAX, MOD, CMPLT
   - `ReduceOps`: SUM, MAX
   - `MovementOps`: RESHAPE, PERMUTE, EXPAND, PAD, SHRINK, STRIDE
   - `LoadOps`: EMPTY, RAND, CONST, FROM, CONTIGUOUS, CUSTOM

4. **ShapeTracker** (`shape/shapetracker.py`): Tracks shape transforms without copying data

5. **Linearizer** (`codegen/linearizer.py`): Generates optimized kernel code

## Development Commands

### Installation
```bash
git clone https://github.com/geohot/tinygrad.git
cd tinygrad
python3 -m pip install -e .
```

### Running Tests
```bash
# Install test dependencies
pip install -e '.[testing]' --extra-index-url https://download.pytorch.org/whl/cpu

# Run all tests
python -m pytest -s -v -n=auto test/

# Run specific test file
python -m pytest test/test_ops.py

# Run specific test class/method
python -m pytest -v -k TestTrain
python ./test/models/test_train.py TestTrain.test_efficientnet

# Run with specific backend
CPU=1 python -m pytest test/
GPU=1 python -m pytest test/
CUDA=1 python -m pytest test/
METAL=1 python -m pytest test/
LLVM=1 python -m pytest test/
CLANG=1 python -m pytest test/
```

### Linting
```bash
# Install linting dependencies
pip install -e '.[linting]'

# Run flake8
flake8 tinygrad/ --indent-size=2 --select=F,E112,E113,E203,E304,E502,E702,E703,E71,E72,E731,W191,W6

# Run pylint
pylint tinygrad/

# Run mypy
mypy tinygrad/ --check-untyped-defs --explicit-package-bases --warn-unreachable

# Run pre-commit hooks (runs all checks including a subset of tests)
pre-commit run --all-files
```

### Debugging
```bash
# Debug levels 1-4 (4 = most verbose: operations, timings, generated code)
DEBUG=3 python3 -c "from tinygrad.tensor import Tensor; print(Tensor.eye(3).numpy())"

# View generated code
DEBUG=4 python3 your_script.py

# Generate computation graph (requires graphviz)
GRAPH=1 python3 your_script.py
# Graph saved to /tmp/net.svg
```

## Code Style and Conventions

### Indentation
- **2 spaces** for indentation (not 4)
- Enforced by flake8 and pylint

### Import Style
```python
from tinygrad.tensor import Tensor
from tinygrad.helpers import dtypes, DEBUG, getenv
from tinygrad.nn.optim import SGD
```

### Type Hints
- Use type hints throughout the codebase
- mypy is run in CI with `--check-untyped-defs`

### Code Quality Guidelines
1. **No boilerplate**: Every line should serve a purpose
2. **Readability first**: Code is written to be read by humans
3. **No code golf**: Low line count is good, but not at the expense of clarity
4. **Conceptual cleanups welcome**: Merging similar functions is high-value work
5. **Test coverage required**: New features must include robust tests

### Pattern Examples

**Lazy Evaluation Pattern**:
```python
a = Tensor.randn(10, 10)  # Creates LazyBuffer, no computation
b = a + 1                  # Still lazy
c = b.realize()            # Forces execution
```

**Function-Based Autograd**:
```python
class Sin(Function):
  def forward(self, x):
    self.x = x
    return x.unary_op(UnaryOps.SIN)
  def backward(self, grad):
    return self.x.cos() * grad
```

**Neural Network Definition**:
```python
class TinyNet:
  def __init__(self):
    self.l1 = Linear(784, 128, bias=False)
    self.l2 = Linear(128, 10, bias=False)

  def __call__(self, x):
    x = self.l1(x).leakyrelu()
    return self.l2(x).log_softmax()
```

## Environment Variables

### Backend Selection
| Variable | Description |
|----------|-------------|
| `CPU=1`  | Use CPU backend |
| `GPU=1`  | Use OpenCL GPU backend |
| `CUDA=1` | Use NVIDIA CUDA backend |
| `METAL=1`| Use Apple Metal backend |
| `LLVM=1` | Use LLVM backend |
| `CLANG=1`| Use Clang/C backend |
| `TORCH=1`| Use PyTorch backend |

### Debugging
| Variable | Description |
|----------|-------------|
| `DEBUG=[1-4]` | Enable debugging output (4 = most verbose) |
| `GRAPH=1` | Generate computation graph visualization |
| `PRINT_PRG=1` | Print generated program code |

### Optimization
| Variable | Description |
|----------|-------------|
| `OPT=[0-4]` | Optimization level |
| `IMAGE=1` | Enable 2D-specific optimizations |
| `FLOAT16=1` | Use float16 for images |

See `docs/env_vars.md` for the complete list.

## Testing Conventions

### Test Structure
Tests compare tinygrad operations against PyTorch:
```python
def helper_test_op(shps, torch_fxn, tinygrad_fxn, atol=1e-6, rtol=1e-3):
    # 1. Create random tensors
    # 2. Run both implementations
    # 3. Compare forward pass
    # 4. Backprop and compare gradients
```

### Test Categories
- `test/test_ops.py`: Comprehensive operation tests vs PyTorch
- `test/test_nn.py`: Neural network module tests
- `test/unit/`: Low-level unit tests (ShapeTracker, Symbolic, etc.)
- `test/models/`: End-to-end model tests
- `test/external/`: Benchmarks and specialized tests

### Pre-commit Tests
Pre-commit runs a subset of CPU tests:
```bash
CPU=1 pytest test/unit/ test/test_ops.py test/test_dtype.py
```

## CI/CD Pipeline

The CI runs on every push and PR:
1. **Linting**: flake8, pylint, mypy
2. **Line count check**: Core tinygrad must be <5000 lines
3. **CPU tests**: Full test suite on CPU
4. **GPU tests**: Tests on OpenCL, CUDA (emulated), Metal
5. **Backend tests**: LLVM, Clang, Torch backends
6. **Model tests**: EfficientNet compilation, openpilot

## Contributing Guidelines

### Bug Fixes
- Always welcome
- Add a test to reproduce the bug
- Submit clean fix with passing CI

### Conceptual Cleanups
- High-value work
- Merge similar functions when possible
- Simplify confusing code
- Ensure good test coverage

### New Features
- Must include robust tests
- Match PyTorch API where applicable
- Only add commonly-used PyTorch/numpy features

### What NOT to Do
- No code golf PRs
- Don't change code you don't understand
- Don't sacrifice readability for performance
- Don't add features without tests

## Common Gotchas

1. **Lazy evaluation**: Operations don't execute until `.realize()` or `.numpy()` is called

2. **No load/store ops**: tinygrad doesn't support tensor indexing with another tensor or assignment at specific indices

3. **Line count limit**: Core `tinygrad/` directory must stay under 5000 lines

4. **2-space indentation**: Not 4 spaces

5. **Backend selection**: Set environment variables before importing tinygrad

## Useful Commands Quick Reference

```bash
# Quick test during development
CPU=1 pytest test/unit/ test/test_ops.py -x

# See what kernels are generated
DEBUG=4 python3 your_script.py

# Check line count
python3 sz.py

# Run all pre-commit checks
pre-commit run --all-files

# Test with specific optimization level
OPT=2 GPU=1 python3 test/external/external_test_opt.py
```
