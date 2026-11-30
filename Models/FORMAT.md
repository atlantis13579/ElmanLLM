# ElmanGraph

ElmanGraph is Elman's model language. Model files use the `.graph` extension and
compile into an ordered, typed C++ DAG. The same DAG executes native operators,
trainable layers, automatic differentiation, kernel fusion and inference.

## Functions and model boundaries

```text
function add(a, b)
{
    return a + b;
}

function main(x1 : Tensor([-1, 2, 2], dtype = Float32),
              x2 : Tensor([-1, 2, 2], dtype = Float32))
    -> (output : Tensor([-1, 2, 2], dtype = Float32))
{
    return add(x1, x2);
}
```

A program has exactly one `main`. Every main input and output has an explicit
`Tensor` annotation. A single unnamed return type, `-> Tensor(...)`, names the
output `output`. Multiple named outputs use `-> (a : Tensor(...), b : Tensor(...))`
and `return a, b;`. Port order is declaration order. Input names must match at
execution. Dtypes, ranks, fixed dimensions and bounds are checked on each call.

`-1` means a dynamic dimension. Other dimensions must be positive integers; `[]`
is a scalar. `max_shape` optionally bounds dimensions. Tensor types describe only
execution contracts; training window sizes do not belong in the type:

```text
function main(tokens : Tensor([-1, -1], dtype = Int32,
                               max_shape = [-1, 256]))
    -> Tensor([-1, -1, 65])
{
    weight = Parameter(shape = [65, 32]);
    hidden = embedding(tokens, weight);
    return linear(hidden, weight);
}
```

`Float32` denotes Float32 tensor storage and is the default dtype. `Float16`,
`Float64`, `Int32`, `Int64` and native lowercase dtype names are also accepted.
The misleading `TF32` storage alias is not supported. CUDA matrix computation
precision is configured separately by the training `matmul_precision` setting
(`fp32` or `tf32`); it never changes the Tensor storage type.

Training input dimensions are supplied independently in the training configuration:

```json
"data": {
    "format": "character_text",
    "path": "input.txt",
    "sample_shape": [256],
    "train_fraction": 0.9
}
```

`data.sample_shape` omits the batch dimension and must contain positive integers
matching fixed axes and respecting `max_shape`. Fully static inputs can omit it.
For language datasets `data.sequence_length` remains a shorthand for the same
one-axis shape; if both fields are present, they must agree. Dynamic axes require
an explicit data shape; the model's maximum is not an implicit training setting.
The same graph can train with `[32]` or `[256]` and infer other legal lengths.
Sampling defaults to the graph's bounded context and can independently specify
`sampling.context_length`. An unbounded dynamic graph requires that sampling
setting. `Tensor(..., sample_shape = ...)` is rejected.

## Constants, types and expressions

```text
const mlp_ratio = 4;
const dropout = 0.1;
const explicit_ratio : int = 4;
const explicit_dropout : float = 0.1;
const causal = true;
const objective = "language_modeling";

function block(x : Tensor, width : int, ratio : int = 4, probability : float = 0.1)
{
    const expanded : int = width * ratio;
    hidden = Linear(x, in_features = width, out_features = expanded);
    hidden = gelu(hidden);
    hidden = Dropout(hidden, probability = probability);
    return Linear(hidden, in_features = expanded, out_features = width);
}
```

Constants use `const name = expression;` with an optional `: type` after the
name. The initializer determines the value type when the annotation is omitted.
Supported annotations are `int`, `float`, `bool`, `str` and `array`. An explicit
`int` requires an exactly integral value within signed 32 bits. Numbers must be
finite; booleans and strings never implicitly become numbers. Constants are
immutable and evaluated in declaration order, both at module scope and inside
functions. The former `const int name = ...;` syntax is rejected.

Untyped helper arguments are Tensor arguments. Scalar/configuration arguments
require explicit types. `Tensor` without a shape is a generic helper argument;
shaped helper annotations enforce their contracts at execution. Helper defaults
are evaluated in parameter order, using the defining module and earlier parameters. Function
locals never capture the caller's locals. Each call has an independent namespace.

Assignments infer their result from expressions. Rebinding a local denotes a new
DAG value, not an in-place tensor write. `+`, `-`, `*`, `/` are elementwise tensor
operations or compile-time numeric arithmetic. `@` is matrix multiplication.
Tensor/scalar arithmetic supports either operand order. Unary `+` and `-` and
parentheses are supported. Multiplication/division bind tighter than addition.
`sqrt(number)` evaluates a numeric constant; `elman.sqrt(tensor)` calls the kernel.
Arrays contain compile-time values. Tuples contain tensors and support destructuring:

```text
q, k, v = split(qkv, size = width, dim = 2);
values, indices = sort(scores, descending = true);
```

Statements require semicolons; function/loop bodies require braces. `#` and `//`
start line comments. Strings use double quotes with JSON-style escape sequences.
Unknown variables, duplicate arguments, unknown configuration fields, invalid
arity, missing returns and unreachable statements are errors. Diagnostics carry
source file, line and column. Tensor-dependent branches, recursion, mutation of
parameters and arbitrary host-language execution are not part of the language.

## Compile-time assertions

```text
const embedding_dim = 384;
const num_heads = 6;
assert(num_heads > 0);
assert(embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads");
```

`assert(condition)` and `assert(condition, message)` require a compile-time bool
and an optional constant string. Assertions can appear at module scope, inside
functions or inside compile-time loops. Module assertions run during loading;
function assertions check each call's concrete configuration before execution.
They create no graph nodes or runtime kernels. False or tensor-dependent conditions
are compile errors with source location and the optional message. The shipped
transformer modules validate head counts and divisibility before constructing
attention operations.

`%` computes the remainder of two exact signed 32-bit integers, rejects zero
divisors, and follows C++ remainder signs. Comparisons `==`, `!=`, `<`, `<=`, `>`,
and `>=` produce compile-time bools. `and`, `or` and `not` require bools; `and` and
`or` short-circuit. Arithmetic binds tighter than comparisons, followed by `not`,
`and`, and `or`. For range checks write `0 < heads and heads < 16`; Python-style
chained ordering comparisons are not supported.
Equality compares values, including array elements, without converting strings or
booleans to numbers; numeric signed zero compares equal to zero.
Tensor comparisons use the explicit native operators, for example `elman.eq`.

## Imports, loops and weights

```text
import "Modules/NanoGPTBlock.graph" as transformer;
const num_layers = 6;

// Inside main, after constructing the input embedding:
for i in range(num_layers) {
    hidden = transformer.NanoGPTBlock(hidden, embedding_dim = 384, num_heads = 6);
}
```

Imports are relative to their containing `.graph` file. Each source file has its
own namespace for constants, functions and imports. `as alias` selects the local
namespace name; without `as`, the filename stem is used. Imported functions are
called through the alias and constants are explicitly read as `alias.constant`.
Neither is injected into the caller's scope. Two modules may both define
`epsilon`, `dropout`, and `block` without a collision. Function defaults and calls
resolve in the defining module, never in the importing module. Namespaces can be
qualified through nested imports, for example `library.attention.block(x)`.

The loader embeds all imported source text into the checkpoint definition and
processes each path once. Duplicate names within one module, duplicate aliases,
missing imports and import cycles are errors. An alias cannot shadow `elman`, a
builtin, a local declaration or another name in its module. Imported files cannot
declare model metadata. Repeated imports through different aliases share the
module definition; each function invocation still creates independent layers.

`range(stop)` and `range(start, stop)` use compile-time integer bounds, with an
exclusive upper bound. Loops unroll during compilation (at most 10,000 iterations).
The loop index is immutable; declarations inside the loop have iteration scope.
Rebinding an existing local carries its value to the next iteration. A loop cannot
return. The compiler also bounds import depth, call depth and expanded DAG size.

Each invocation of `Linear`, `Conv2d`, `LayerNorm`, `BatchNorm2d`, `GroupNorm` or
`Parameter` owns persistent registered state. Function calls and loop iterations
create independent instances, with deterministic checkpoint names. To tie weights,
create one `Parameter` and pass that Tensor to multiple native operations, as the
shipped language models do for embedding and projection. Gradients accumulate into
that single parameter. Evaluation disables dropout and autograd; persistent
normalization buffers survive checkpoints.

## Exported native operators

`Kernals.graph` declares the tensor-only native operators and trainable layers.
Its `extern function` signatures are embedded into the library at build time;
model execution does not read the catalog from the working directory. The catalog
is the source of argument names, arity, configuration types/defaults and enums.
Model files cannot introduce new extern implementations.

Native tensor operands may be positional or named. Configuration arguments are
keyword-only. Positional arguments cannot follow named arguments. Optional tensor
operands may be omitted at the end; variadic inputs accept multiple tensors or a
Tensor tuple. Variadic outputs such as `split` require explicit destructuring to
establish the output count. Direct calls use `relu(x)` or `elman.relu(x)`; the
qualified form bypasses a same-named user function. Nested native namespaces use
dots, for example `elman.flux2.apply_rotary(heads, table)`.

Symbolic dimension strings in extern signatures document native shape contracts;
the native kernels enforce actual operand shape, backend and dtype restrictions.
Native APIs requiring non-Tensor C++ objects and external model-import aliases
remain separate interfaces.

## Model metadata and persistence

```text
model(name = "nanoGPT", architecture = "nanogpt", task = "language_modeling",
      output_features = 65,
      characters = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");
```

The optional `model(...)` declaration supplies training/checkpoint identity and
dataset semantics. Tasks are `regression`, `classification`, and
`language_modeling`; `characters` enables the character tokenizer. Without the
declaration the model is named `Graph`, has regression semantics, and infers its
output width from the first result's final static dimension (or 1).

`read_model_definition(path)` loads and compiles a file. `parse_model_definition`
compiles an in-memory source string. `create_model` consumes the resulting source
bundle; `GraphModel::forward(TensorMap, ...)` exposes all main ports. Inference,
training and checkpoint loading use the same compiled program.

Training configurations, metrics, graph inspection reports and checkpoint metadata
retain their existing JSON containers. They do not describe executable ElmanGraph
model layers. The former version-2 JSON model reader, `$include`, `$parameter`
substitution, JSON Graph/Sequence/Subgraph expansion and model files are removed.
Old model checkpoints are not reinterpreted: source contracts and parameter names
have changed. Source bundles normalize UTF-8 BOMs and line endings, embed imports,
and reject checkpoint definition mismatches.
