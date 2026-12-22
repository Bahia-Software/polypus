//! OpenQASM 2.0 import.
//!
//! Parses the subset of OpenQASM 2.0 emitted by this crate's exporter
//! ([`crate::qasm`]) plus the common `qelib1.inc` vocabulary produced by other
//! toolchains (notably Qiskit's `qasm2.dumps`):
//!
//! - Gates: all of Qiskit's `qelib1.inc` — `h x y z s t sdg tdg id u0 sx sxdg
//!   rx ry rz p u1 u2 u3 u U cx CX cz cy ch csx swap ccx cswap rzz rxx cp crx
//!   cry crz cu1 cu3 cu rccx rc3x c3x c3sqrtx c4x`. Each is represented
//!   one-to-one and re-emitted under the same name — nothing is decomposed or
//!   re-spelled here (`p`, `u1`, `u2`, `u`, `u3` all stay as written) — except
//!   the language builtins `U` and `CX`, re-emitted as `u` and `cx`, which is
//!   what Qiskit names them too. `id` is an instruction of its own, never
//!   dropped.
//! - `gate` declarations (`gate name(params) qargs { body }`): each call of a
//!   declared gate is one [`GateInstruction::Custom`] instruction, and the
//!   exporter re-emits the declaration verbatim plus the call — the body is
//!   never expanded into the circuit (see [`crate::custom_gate`]).
//! - `barrier`, `measure` (including register broadcast `measure q -> c;`).
//! - Multiple `qreg`/`creg` declarations, flattened into one index space in
//!   declaration order.
//! - Register broadcasting on gate arguments per the QASM 2.0 spec, for gates
//!   of any arity.
//! - Angle expressions: numbers, `pi`, `+ - * / ^`, unary minus, and the
//!   spec's unary functions `sin cos tan exp ln sqrt` — constant at top level,
//!   over the formal parameters inside a gate body.
//!
//! Dynamic programs are imported (ADR 0011): `reset q;`, gates after a
//! measurement, and the single-bit condition `if (f == 1) <gate>;` on a
//! one-bit `creg` become [`GateInstruction::Reset`] and
//! [`GateInstruction::IfBit`] (a broadcast `if` conditions each expansion).
//! Classical bits are numbered by `creg` declaration order. Any other `if`
//! (`== 0`, another value, a register wider than one bit, a conditioned
//! `reset`, `measure` or `barrier`) is rejected with the reason and a pointer
//! to the supported form.
//!
//! Unsupported statements (`opaque`, the other `if` forms) and gates that are
//! neither built in nor declared are rejected with a [`CircuitError::Parse`]
//! carrying the 1-based line number and naming the construct — never silently
//! dropped.
//!
//! This is an **untrusted input surface**, so resource limits guard against
//! denial-of-service inputs, each surfaced as a [`CircuitError::Parse`]. The
//! budgets of [`crate::limits`] are shared with the OpenQASM 3 importer:
//! - the source may be at most [`MAX_SOURCE_BYTES`](crate::limits::MAX_SOURCE_BYTES) long, and each identifier,
//!   number or string at most [`MAX_TOKEN_BYTES`](crate::limits::MAX_TOKEN_BYTES); the source is lexed as it
//!   is parsed, never materialised as a token list;
//! - the program may produce at most [`MAX_INSTRUCTIONS`](crate::limits::MAX_INSTRUCTIONS) instructions after
//!   register broadcasting (checked before a statement is expanded), its
//!   barriers may list at most [`MAX_BARRIER_OPERANDS`](crate::limits::MAX_BARRIER_OPERANDS) qubits in total, and
//!   it may declare at most [`MAX_DECLARATIONS`](crate::limits::MAX_DECLARATIONS) gates;
//! - the total declared qubits, and separately classical bits, may not exceed
//!   [`MAX_REGISTER_BITS`] (no multi-gigabyte index vector from a hostile
//!   `qreg q[4000000000];`);
//! - angle expressions may nest at most [`MAX_EXPR_DEPTH`] levels (no stack
//!   overflow from `((((…))))` or `----…-1`); long flat sums and products are
//!   evaluated iteratively; one parameter list may hold at most
//!   [`MAX_EXPR_NODES`] nodes, and gate bodies, whose expressions are kept, at
//!   most [`MAX_PROGRAM_NODES`](crate::limits::MAX_PROGRAM_NODES) together;
//! - a gate declaration may nest calls at most [`MAX_GATE_NESTING`] levels and
//!   its full expansion may visit at most [`MAX_GATE_EXPANSION`] body
//!   statements (no exponential blow-up from a few nested lines), and
//!   validating all calls visits at most [`MAX_VALIDATED_EXPANSION`] in total.
//!
//! OpenQASM 2.0 has no free parameters, so imported circuits are always fully
//! concrete (`num_params == 0`).

use crate::circuit::ParameterizedCircuit;
use crate::custom_gate::{
    BodyOp, CustomGate, DefinitionError, GateDefinition, MAX_GATE_EXPANSION, MAX_GATE_NESTING,
};
use crate::error::CircuitError;
// Bounds parser recursion so untrusted input like `((((…))))` or `----…-1`
// cannot overflow the stack. Legitimate `qelib1.inc` angle expressions
// (`pi/2`, `-pi/4`, `(1+2)*pi`, …) nest only a handful of levels.
use crate::expr::{Constant, Dialect, EvalError, Formal, FormalExpr, Function, Node};
use crate::expr::{MAX_EXPR_DEPTH, MAX_EXPR_NODES};
use crate::gate::{first_repeated_qubit, GateInstruction, GateParam};
pub(crate) use crate::limits::MAX_REGISTER_BITS;
use crate::limits::{
    check_declarations, check_instructions, check_source, check_token, spend_barrier_operands,
    spend_nodes, MAX_VALIDATED_EXPANSION,
};
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

/// Shorthand for building a [`CircuitError::Parse`].
/// How the importers' refusals of a dynamic program begin or read, for
/// [`CircuitError::is_dynamic_program`]. The OpenQASM 3 importer refuses every
/// `if`, `reset` and gate after a measurement (ADR 0011); the OpenQASM 2.0
/// importer reads them and refuses only the `if` forms Polypus cannot express
/// ([`IF_FORM_UNSUPPORTED`]).
pub(crate) const IF_UNSUPPORTED: &str = "'if' statements are not supported";
pub(crate) const RESET_UNSUPPORTED: &str = "'reset' is not supported";
pub(crate) const GATE_AFTER_MEASURE: &str =
    "after it was measured: the OpenQASM 3 importer does not read dynamic circuits";
pub(crate) const IF_FORM_UNSUPPORTED: &str = "this 'if' form is not supported";

/// Whether OpenQASM 2.0 `src` has a statement that starts with `reset` or
/// `if`, found by a token scan that needs no valid program. For text that does
/// not parse: dynamic text that fails before its dynamic construct is still
/// dynamic. (A `//` comment is skipped; a string is not read.)
pub fn qasm2_has_dynamic_statement(src: &str) -> bool {
    let mut statement_start = true;
    let mut rest = src;
    while let Some(c) = rest.chars().next() {
        if c.is_whitespace() {
            rest = &rest[c.len_utf8()..];
        } else if rest.starts_with("//") {
            rest = &rest[rest.find('\n').unwrap_or(rest.len())..];
        } else if matches!(c, ';' | '{' | '}') {
            statement_start = true;
            rest = &rest[1..];
        } else if c.is_ascii_alphabetic() || c == '_' {
            let end = rest
                .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
                .unwrap_or(rest.len());
            if statement_start && matches!(&rest[..end], "reset" | "if") {
                return true;
            }
            statement_start = false;
            rest = &rest[end..];
        } else {
            statement_start = false;
            rest = &rest[c.len_utf8()..];
        }
    }
    false
}

pub(crate) fn err(line: usize, message: impl Into<String>) -> CircuitError {
    CircuitError::Parse {
        line,
        message: message.into(),
        dynamic: false,
    }
}

// ─────────────────────────────── Lexer ───────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Int(usize),
    Real(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Arrow,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    /// `{`, `}`, `=`: legal QASM 2.0 grammar (gate bodies, `if` conditions).
    /// Lexed so the parser can reject the *statement* with a useful message
    /// instead of the lexer choking on the character.
    LBrace,
    RBrace,
    Eq,
    /// `==`, the comparison of an `if` condition.
    EqEq,
}

impl Tok {
    /// Human-readable token name for error messages.
    fn describe(&self) -> String {
        match self {
            Tok::Ident(s) => format!("'{s}'"),
            Tok::Int(v) => format!("'{v}'"),
            Tok::Real(v) => format!("'{v}'"),
            Tok::Str(_) => "string literal".into(),
            Tok::LParen => "'('".into(),
            Tok::RParen => "')'".into(),
            Tok::LBracket => "'['".into(),
            Tok::RBracket => "']'".into(),
            Tok::Comma => "','".into(),
            Tok::Semi => "';'".into(),
            Tok::Arrow => "'->'".into(),
            Tok::Plus => "'+'".into(),
            Tok::Minus => "'-'".into(),
            Tok::Star => "'*'".into(),
            Tok::Slash => "'/'".into(),
            Tok::Caret => "'^'".into(),
            Tok::LBrace => "'{'".into(),
            Tok::RBrace => "'}'".into(),
            Tok::Eq => "'='".into(),
            Tok::EqEq => "'=='".into(),
        }
    }
}

/// One token, with its 1-based line and the byte offset in the source where
/// it starts, so the parser can recover source text verbatim (the text of a
/// `gate` declaration).
#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    line: usize,
    start: usize,
}

/// Tokenizes `src` on demand, one token at a time, tracking 1-based line
/// numbers. Comments (`// …`) and whitespace are skipped. Only the token being
/// read is ever held, so lexing takes no memory beyond the source itself.
struct Lexer<'src> {
    src: &'src str,
    pos: usize,
    line: usize,
}

impl Lexer<'_> {
    /// The next token, or `None` at the end of the source. An error leaves
    /// the lexer where it is, so asking again reports the same error.
    fn next_token(&mut self) -> Result<Option<Token>, CircuitError> {
        loop {
            let rest = &self.src[self.pos..];
            let Some(c) = rest.chars().next() else {
                return Ok(None);
            };
            let (start, line) = (self.pos, self.line);
            let punct = match c {
                '(' => Some(Tok::LParen),
                ')' => Some(Tok::RParen),
                '[' => Some(Tok::LBracket),
                ']' => Some(Tok::RBracket),
                ',' => Some(Tok::Comma),
                ';' => Some(Tok::Semi),
                '+' => Some(Tok::Plus),
                '*' => Some(Tok::Star),
                '^' => Some(Tok::Caret),
                '{' => Some(Tok::LBrace),
                '}' => Some(Tok::RBrace),
                '=' if rest.starts_with("==") => {
                    self.pos += 1;
                    Some(Tok::EqEq)
                }
                '=' => Some(Tok::Eq),
                '-' if rest.starts_with("->") => {
                    self.pos += 1;
                    Some(Tok::Arrow)
                }
                '-' => Some(Tok::Minus),
                '/' if !rest.starts_with("//") => Some(Tok::Slash),
                _ => None,
            };
            if let Some(tok) = punct {
                self.pos += 1;
                return Ok(Some(Token { tok, line, start }));
            }
            let tok = match c {
                '\n' => {
                    self.line += 1;
                    self.pos += 1;
                    continue;
                }
                _ if c.is_whitespace() => {
                    self.pos += c.len_utf8();
                    continue;
                }
                '/' => {
                    self.pos += rest.find('\n').unwrap_or(rest.len());
                    continue;
                }
                '"' => {
                    let body = &rest[1..];
                    let len = match body.find(['"', '\n']) {
                        Some(len) if body[len..].starts_with('"') => len,
                        _ => return Err(err(line, "unterminated string literal")),
                    };
                    check_token(len + 2, line)?;
                    self.pos += len + 2;
                    Tok::Str(body[..len].to_string())
                }
                _ if c.is_ascii_digit() || c == '.' => self.number(rest, line)?,
                _ if c.is_ascii_alphabetic() || c == '_' => {
                    let len = rest
                        .bytes()
                        .position(|b| !(b.is_ascii_alphanumeric() || b == b'_'))
                        .unwrap_or(rest.len());
                    check_token(len, line)?;
                    self.pos += len;
                    Tok::Ident(rest[..len].to_string())
                }
                other => return Err(err(line, format!("unexpected character '{other}'"))),
            };
            return Ok(Some(Token { tok, line, start }));
        }
    }

    /// A numeric literal starting at `rest`: digits, an optional fraction and
    /// an optional exponent.
    fn number(&mut self, rest: &str, line: usize) -> Result<Tok, CircuitError> {
        let bytes = rest.as_bytes();
        let digits = |from: usize| {
            from + bytes[from..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count()
        };
        let mut len = digits(0);
        let mut is_real = false;
        if bytes.get(len) == Some(&b'.') {
            is_real = true;
            len = digits(len + 1);
        }
        if matches!(bytes.get(len), Some(b'e' | b'E')) {
            is_real = true;
            len += 1;
            if matches!(bytes.get(len), Some(b'+' | b'-')) {
                len += 1;
            }
            len = digits(len);
        }
        check_token(len, line)?;
        self.pos += len;
        let text = &rest[..len];
        if is_real {
            let v: f64 = text
                .parse()
                .map_err(|_| err(line, format!("invalid number '{text}'")))?;
            Ok(Tok::Real(v))
        } else if let Ok(v) = text.parse::<usize>() {
            Ok(Tok::Int(v))
        } else {
            // Too large for a register size or index, but still a valid
            // number in an expression (it is lexed as the nearest `f64`, as
            // Qiskit does); where an index is required, the parser reports
            // the real token.
            let v: f64 = text
                .parse()
                .map_err(|_| err(line, format!("invalid integer '{text}'")))?;
            Ok(Tok::Real(v))
        }
    }
}

// ──────────────────────────── Gate vocabulary ────────────────────────────

/// Builds one instruction from its angle parameters and qubit operands, both
/// already checked against the gate's signature.
type BuildGate = fn(&[GateParam], &[usize]) -> GateInstruction;

/// A built-in gate: its OpenQASM 2.0 spelling and signature, and its IR
/// constructor.
pub(crate) struct BuiltinGate {
    /// Spelling in OpenQASM 2.0 source.
    pub(crate) name: &'static str,
    /// Number of angle parameters.
    pub(crate) params: usize,
    /// Number of qubit arguments.
    pub(crate) qubits: usize,
    /// The IR constructor.
    pub(crate) build: BuildGate,
}

// A row is identified by its (unique) spelling; comparing the constructor's
// function pointer would be meaningless.
impl PartialEq for BuiltinGate {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl std::fmt::Debug for BuiltinGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BuiltinGate({})", self.name)
    }
}

impl BuiltinGate {
    /// The name the OpenQASM 2.0 exporter writes the gate's instruction
    /// with: its own spelling, except the language builtins `U` and `CX`,
    /// which it writes as `u` and `cx` (as Qiskit names them). The unit tests
    /// check every row against the exporter.
    pub(crate) fn exported_name(&self) -> &'static str {
        match self.name {
            "U" => "u",
            "CX" => "cx",
            other => other,
        }
    }
}

const fn builtin(
    name: &'static str,
    params: usize,
    qubits: usize,
    build: BuildGate,
) -> BuiltinGate {
    BuiltinGate {
        name,
        params,
        qubits,
        build,
    }
}

/// The importer's whole gate vocabulary (the `qelib1.inc` gates it accepts),
/// in one table. Supporting a new gate is one row here, plus the other places
/// contract C-2 lists (exporter, simulator, QIR, bindings); the unit tests
/// check every row against the exporter. A `static` (not a `const`), so the
/// lookup index can hand out `&'static` references into this one table.
static BUILTIN_GATES: &[BuiltinGate] = &[
    // ── 1-qubit, no parameters ──
    builtin("h", 0, 1, |_, q| GateInstruction::H(q[0])),
    builtin("x", 0, 1, |_, q| GateInstruction::X(q[0])),
    builtin("y", 0, 1, |_, q| GateInstruction::Y(q[0])),
    builtin("z", 0, 1, |_, q| GateInstruction::Z(q[0])),
    builtin("s", 0, 1, |_, q| GateInstruction::S(q[0])),
    builtin("t", 0, 1, |_, q| GateInstruction::T(q[0])),
    builtin("sdg", 0, 1, |_, q| GateInstruction::Sdg(q[0])),
    builtin("tdg", 0, 1, |_, q| GateInstruction::Tdg(q[0])),
    // Kept, not dropped: it counts towards the gate count and depth the source
    // program (and Qiskit) reports.
    builtin("id", 0, 1, |_, q| GateInstruction::Id(q[0])),
    // ── 1-qubit rotations ──
    builtin("rx", 1, 1, |p, q| GateInstruction::Rx {
        qubit: q[0],
        theta: p[0],
    }),
    builtin("ry", 1, 1, |p, q| GateInstruction::Ry {
        qubit: q[0],
        theta: p[0],
    }),
    builtin("rz", 1, 1, |p, q| GateInstruction::Rz {
        qubit: q[0],
        theta: p[0],
    }),
    // ── 1-qubit generic family: every spelling kept ──
    builtin("p", 1, 1, |p, q| GateInstruction::P {
        qubit: q[0],
        lam: p[0],
    }),
    builtin("u1", 1, 1, |p, q| GateInstruction::U1 {
        qubit: q[0],
        lam: p[0],
    }),
    builtin("u2", 2, 1, |p, q| GateInstruction::U2 {
        qubit: q[0],
        phi: p[0],
        lam: p[1],
    }),
    builtin("u3", 3, 1, |p, q| GateInstruction::U {
        qubit: q[0],
        theta: p[0],
        phi: p[1],
        lam: p[2],
    }),
    builtin("u", 3, 1, u_gate),
    // The language builtin `U` is Qiskit's `u` (it names both `u`), so it is
    // re-emitted as `u`: the same instruction for any Qiskit consumer.
    builtin("U", 3, 1, u_gate),
    // ── 2-qubit gates ──
    builtin("cx", 0, 2, |_, q| GateInstruction::Cx(q[0], q[1])),
    builtin("CX", 0, 2, |_, q| GateInstruction::Cx(q[0], q[1])),
    builtin("cz", 0, 2, |_, q| GateInstruction::Cz(q[0], q[1])),
    builtin("swap", 0, 2, |_, q| GateInstruction::Swap(q[0], q[1])),
    builtin("rzz", 1, 2, |p, q| GateInstruction::Rzz {
        q0: q[0],
        q1: q[1],
        theta: p[0],
    }),
    builtin("rxx", 1, 2, |p, q| GateInstruction::Rxx {
        q0: q[0],
        q1: q[1],
        theta: p[0],
    }),
    builtin("cp", 1, 2, |p, q| GateInstruction::Cp {
        q0: q[0],
        q1: q[1],
        theta: p[0],
    }),
    // ── The rest of qelib1.inc: every one kept under its own spelling ──
    builtin("sx", 0, 1, |_, q| GateInstruction::Sx(q[0])),
    builtin("sxdg", 0, 1, |_, q| GateInstruction::Sxdg(q[0])),
    builtin("cy", 0, 2, |_, q| GateInstruction::Cy(q[0], q[1])),
    builtin("ch", 0, 2, |_, q| GateInstruction::Ch(q[0], q[1])),
    builtin("csx", 0, 2, |_, q| GateInstruction::Csx(q[0], q[1])),
    builtin("ccx", 0, 3, |_, q| GateInstruction::Ccx(q[0], q[1], q[2])),
    builtin("cswap", 0, 3, |_, q| {
        GateInstruction::Cswap(q[0], q[1], q[2])
    }),
    builtin("crx", 1, 2, |p, q| GateInstruction::Crx {
        control: q[0],
        target: q[1],
        theta: p[0],
    }),
    builtin("cry", 1, 2, |p, q| GateInstruction::Cry {
        control: q[0],
        target: q[1],
        theta: p[0],
    }),
    builtin("crz", 1, 2, |p, q| GateInstruction::Crz {
        control: q[0],
        target: q[1],
        theta: p[0],
    }),
    // The same operator as `cp`, but its own instruction: `cu1` stays `cu1`.
    builtin("cu1", 1, 2, |p, q| GateInstruction::Cu1 {
        q0: q[0],
        q1: q[1],
        theta: p[0],
    }),
    builtin("cu3", 3, 2, |p, q| GateInstruction::Cu3 {
        control: q[0],
        target: q[1],
        theta: p[0],
        phi: p[1],
        lam: p[2],
    }),
    builtin("cu", 4, 2, |p, q| GateInstruction::Cu {
        control: q[0],
        target: q[1],
        theta: p[0],
        phi: p[1],
        lam: p[2],
        gamma: p[3],
    }),
    builtin("u0", 1, 1, |p, q| GateInstruction::U0 {
        qubit: q[0],
        gamma: p[0],
    }),
    builtin("rccx", 0, 3, |_, q| GateInstruction::Rccx(q[0], q[1], q[2])),
    builtin("rc3x", 0, 4, |_, q| {
        GateInstruction::Rc3x(q[0], q[1], q[2], q[3])
    }),
    builtin("c3x", 0, 4, |_, q| {
        GateInstruction::C3x(q[0], q[1], q[2], q[3])
    }),
    builtin("c3sqrtx", 0, 4, |_, q| {
        GateInstruction::C3sqrtx(q[0], q[1], q[2], q[3])
    }),
    builtin("c4x", 0, 5, |_, q| {
        GateInstruction::C4x(q[0], q[1], q[2], q[3], q[4])
    }),
];

/// `u(θ, φ, λ)` and the builtin `U(θ, φ, λ)`.
fn u_gate(p: &[GateParam], q: &[usize]) -> GateInstruction {
    GateInstruction::UGate {
        qubit: q[0],
        theta: p[0],
        phi: p[1],
        lam: p[2],
    }
}

/// Look up a built-in gate by its OpenQASM 2.0 spelling (O(1): the table is
/// indexed once, on first use).
pub(crate) fn builtin_gate(name: &str) -> Option<&'static BuiltinGate> {
    static INDEX: OnceLock<HashMap<&'static str, &'static BuiltinGate>> = OnceLock::new();
    INDEX
        .get_or_init(|| BUILTIN_GATES.iter().map(|g| (g.name, g)).collect())
        .get(name)
        .copied()
}

/// Check a gate application's parameter and argument counts against the
/// gate's `(parameters, qubits)` signature.
pub(crate) fn check_signature(
    name: &str,
    (want_params, want_qubits): (usize, usize),
    (got_params, got_qubits): (usize, usize),
    line: usize,
) -> Result<(), CircuitError> {
    if got_params != want_params {
        return Err(err(
            line,
            format!("gate '{name}' expects {want_params} parameter(s), found {got_params}"),
        ));
    }
    if got_qubits != want_qubits {
        return Err(err(
            line,
            format!("gate '{name}' expects {want_qubits} argument(s), found {got_qubits}"),
        ));
    }
    Ok(())
}

/// Qiskit's multi-controlled gate families, whose control count varies from
/// call to call; there is no fixed-signature built-in for them.
const MULTI_CONTROLLED: [&str; 17] = [
    "mcx",
    "mcx_gray",
    "mcx_recursive",
    "mcx_vchain",
    "mcphase",
    "mcp",
    "mcu1",
    "mcu2",
    "mcu3",
    "mcu",
    "mcrx",
    "mcry",
    "mcrz",
    "mcr",
    "mcsx",
    "mcy",
    "mcz",
];

/// The error for a gate that is neither built in nor declared, naming the
/// construct and the limitation behind it.
fn unsupported_gate(name: &str, line: usize) -> CircuitError {
    let reason = if MULTI_CONTROLLED.contains(&name) {
        "multi-controlled gates with an arbitrary number of controls are a known limitation; a program that declares it with a `gate` block (as Qiskit's exporter does) is supported"
    } else {
        "it is neither a qelib1.inc gate nor declared with a `gate` block"
    };
    err(line, format!("unsupported gate '{name}': {reason}"))
}

/// A declaration's source text with its line endings normalised: every run
/// of carriage returns before a line feed is dropped, so CRLF (and CR CR LF,
/// …) becomes LF, and a carriage return anywhere else is kept. Normalising
/// twice changes nothing, which keeps the export a fixed point: a single
/// `replace("\r\n", "\n")` turns `\r\r\n` into `\r\n`, so each import and
/// export dropped one more carriage return.
pub(crate) fn normalize_line_endings(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut returns = 0;
    for c in text.chars() {
        match c {
            '\r' => returns += 1,
            '\n' => {
                returns = 0;
                out.push('\n');
            }
            other => {
                out.extend(std::iter::repeat_n('\r', returns));
                returns = 0;
                out.push(other);
            }
        }
    }
    out.extend(std::iter::repeat_n('\r', returns));
    out
}

/// Whether `name` is a keyword of the OpenQASM 2.0 expression grammar — `pi`
/// or one of its unary functions — rather than an identifier. A gate
/// declaration may not use one as the name of the gate, of a parameter or of
/// an argument (Qiskit rejects these too): in a body, a parameter named `pi`
/// would otherwise silently mean the constant.
fn is_expression_keyword(name: &str) -> bool {
    name == "pi" || Function::from_qasm2_name(name).is_some()
}

// ─────────────────────────────── Parser ──────────────────────────────────

/// A declared register, mapped into the flat global index space.
struct Reg {
    name: String,
    offset: usize,
    size: usize,
}

/// One resolved gate/measure argument: either a single (global) bit index or
/// a whole register expanded to its indices.
pub(crate) struct ArgIndices {
    pub(crate) indices: Vec<usize>,
    /// `true` when the argument was a bare register name (participates in
    /// broadcasting), `false` for `name[i]`.
    pub(crate) is_register: bool,
}

/// Register broadcasting, shared with the OpenQASM 3 importer (see
/// `Parser::broadcast`).
pub(crate) fn broadcast(args: &[ArgIndices], line: usize) -> Result<Vec<Vec<usize>>, CircuitError> {
    Parser::broadcast(args, line)
}

/// How many applications broadcasting `args` makes: the length of the
/// register arguments (checked equal by `broadcast`), or 1 without any.
fn broadcast_span(args: &[ArgIndices]) -> usize {
    args.iter()
        .filter(|a| a.is_register)
        .map(|a| a.indices.len())
        .max()
        .unwrap_or(1)
}

/// The distinct-qubits check, shared with the OpenQASM 3 importer (see
/// `Parser::check_distinct`).
pub(crate) fn check_distinct(qubits: &[usize], line: usize) -> Result<(), CircuitError> {
    Parser::check_distinct(qubits, line)
}

/// The importers' terminal check: a unitary on one of the qubits already
/// `measured` makes a dynamic program, which neither importer reads yet
/// (ADR 0011), so it is rejected with the offending line.
pub(crate) fn check_terminal(
    measured: &BTreeSet<usize>,
    gate: &GateInstruction,
    line: usize,
) -> Result<(), CircuitError> {
    // The first measured operand in operand order, for any arity.
    let violated = gate
        .acts_on()
        .qubits()
        .iter()
        .copied()
        .find(|q| measured.contains(q));
    match violated {
        Some(q) => Err(err(
            line,
            format!(
                "gate acts on qubit {q} {GATE_AFTER_MEASURE} (docs/adr/0011-dynamic-circuits.md)"
            ),
        )),
        None => Ok(()),
    }
}

/// The importers' canonicalisation of an instruction stream over `n` qubits:
///
/// - A maximal run `measure q[0]->c[0]; … measure q[n-1]->c[n-1];`
///   covering every qubit collapses to [`GateInstruction::MeasureAll`]
///   (matches both this crate's `measure q -> c;` and Qiskit's expanded
///   per-qubit form).
/// - A barrier listing every qubit in order becomes the whole-register
///   barrier.
///
/// Both rewrites are semantically identity; they exist so that
/// export → import → export is byte-stable, in OpenQASM 2.0 and 3 alike: the
/// exporters of both write this canonical form ([`normalized`]), so the
/// importers and the exporters agree on it. The importers rewrite their
/// instructions in place, never holding a second copy of them.
pub(crate) fn normalize(gates: &mut Vec<GateInstruction>, n: usize) {
    let (mut read, mut write) = (0, 0);
    while read < gates.len() {
        // `write <= read`: the instructions `canonical` reads are untouched.
        let (gate, consumed) = canonical(gates, read, n).unwrap_or_else(|| {
            (
                std::mem::replace(&mut gates[read], GateInstruction::MeasureAll),
                1,
            )
        });
        gates[write] = gate;
        write += 1;
        read += consumed;
    }
    gates.truncate(write);
}

/// The instructions of [`normalize`], without copying the ones it keeps: for
/// an export (the OpenQASM 2.0 and the OpenQASM 3 one), which only borrows the
/// circuit.
pub(crate) fn normalized(
    gates: &[GateInstruction],
    n: usize,
) -> impl Iterator<Item = Cow<'_, GateInstruction>> {
    let mut i = 0;
    std::iter::from_fn(move || {
        let gate = gates.get(i)?;
        Some(match canonical(gates, i, n) {
            Some((gate, consumed)) => {
                i += consumed;
                Cow::Owned(gate)
            }
            None => {
                i += 1;
                Cow::Borrowed(gate)
            }
        })
    })
}

/// The canonical form of the instructions from `gates[i]` (see [`normalize`])
/// and how many it replaces, or `None` when `gates[i]` stays as it is.
fn canonical(gates: &[GateInstruction], i: usize, n: usize) -> Option<(GateInstruction, usize)> {
    let full_measure_run = n > 0
        && i + n <= gates.len()
        && (0..n).all(|k| gates[i + k] == GateInstruction::Measure { qubit: k, cbit: k });
    if full_measure_run {
        return Some((GateInstruction::MeasureAll, n));
    }
    match &gates[i] {
        GateInstruction::Barrier(v)
            if !v.is_empty() && v.len() == n && v.iter().enumerate().all(|(k, &q)| k == q) =>
        {
            Some((GateInstruction::Barrier(Vec::new()), 1))
        }
        _ => None,
    }
}

/// One parsed angle expression: its nodes in postfix order, and the source
/// line of each division, so a constant expression that divides by zero is
/// reported where the division is.
struct ParsedExpr {
    nodes: Vec<Node<Formal>>,
    div_lines: Vec<(usize, usize)>,
}

impl ParsedExpr {
    fn push(&mut self, node: Node<Formal>) {
        self.nodes.push(node);
    }

    fn push_div(&mut self, line: usize) {
        self.div_lines.push((self.nodes.len(), line));
        self.nodes.push(Node::Div);
    }

    /// Evaluate a constant (top-level) expression that starts on `line` as an
    /// angle. A division by zero is reported on the division's own line.
    fn eval_constant(self, line: usize, stack: &mut Vec<f64>) -> Result<f64, CircuitError> {
        let div_lines = self.div_lines;
        FormalExpr::from_nodes(self.nodes)
            .eval_angle(&[], stack)
            .map_err(|e| {
                let line = match e {
                    EvalError::DivisionByZero { at } => div_lines
                        .iter()
                        .find(|&&(position, _)| position == at)
                        .map_or(line, |&(_, line)| line),
                    _ => line,
                };
                err(line, e.to_string())
            })
    }
}

struct Parser<'src> {
    /// The source, for recovering a `gate` declaration's text verbatim.
    src: &'src str,
    lexer: Lexer<'src>,
    /// The token after the ones consumed (`None` at the end of the source),
    /// or the error lexing it.
    ahead: Result<Option<Token>, CircuitError>,
    /// Line and start offset of the last token consumed.
    last_line: usize,
    last_start: usize,
    qregs: Vec<Reg>,
    cregs: Vec<Reg>,
    num_qubits: usize,
    num_cbits: usize,
    gates: Vec<GateInstruction>,
    /// The classical bit the `if` being parsed reads: every gate pushed while
    /// it is set becomes an `IfBit` on it.
    condition: Option<usize>,
    /// Qubits already measured, and whether a dynamic construct (a `reset`,
    /// an `if`, a gate on a measured qubit) has been read: a parse error that
    /// follows one still marks the program dynamic.
    measured: BTreeSet<usize>,
    seen_dynamic: bool,
    /// Gates declared so far with `gate` blocks, by name.
    gate_defs: HashMap<String, Arc<GateDefinition>>,
    /// Formal parameter names in scope while parsing a gate body (`None` at
    /// top level, where expressions are constant).
    param_scope: Option<Vec<String>>,
    /// Body statements the importer may still visit to validate calls of
    /// declared gates (see [`MAX_VALIDATED_EXPANSION`]).
    expansion_budget: usize,
    /// Qubits the barriers so far list (see [`MAX_BARRIER_OPERANDS`](crate::limits::MAX_BARRIER_OPERANDS)).
    barrier_operands: usize,
    /// Expression nodes in the parameter list being read (see
    /// [`MAX_EXPR_NODES`]).
    list_nodes: usize,
    /// Expression nodes kept in gate bodies so far (see
    /// [`MAX_PROGRAM_NODES`](crate::limits::MAX_PROGRAM_NODES)).
    body_nodes: usize,
}

/// Parse a complete OpenQASM 2.0 program into a (fully concrete)
/// [`ParameterizedCircuit`]. Entry point used by
/// [`ParameterizedCircuit::from_qasm2`].
pub(crate) fn parse_qasm2(src: &str) -> Result<ParameterizedCircuit, CircuitError> {
    check_source(src)?;
    let mut lexer = Lexer {
        src,
        pos: 0,
        line: 1,
    };
    let mut p = Parser {
        src,
        ahead: lexer.next_token(),
        lexer,
        last_line: 1,
        last_start: 0,
        qregs: Vec::new(),
        cregs: Vec::new(),
        num_qubits: 0,
        num_cbits: 0,
        gates: Vec::new(),
        condition: None,
        measured: BTreeSet::new(),
        seen_dynamic: false,
        gate_defs: HashMap::new(),
        param_scope: None,
        expansion_budget: MAX_VALIDATED_EXPANSION,
        barrier_operands: 0,
        list_nodes: 0,
        body_nodes: 0,
    };
    let result = p.header().and_then(|()| {
        while !p.at_end() {
            p.statement()?;
        }
        Ok(())
    });
    match result {
        Ok(()) => Ok(p.finish()),
        Err(CircuitError::Parse { line, message, .. }) => Err(CircuitError::Parse {
            line,
            message,
            dynamic: p.seen_dynamic,
        }),
        Err(other) => Err(other),
    }
}

impl Parser<'_> {
    // ── Token-stream helpers ─────────────────────────────────────────────

    fn at_end(&self) -> bool {
        matches!(self.ahead, Ok(None))
    }

    /// Line of the current (or last) token, for error reporting.
    fn line(&self) -> usize {
        match &self.ahead {
            Ok(Some(token)) => token.line,
            _ => self.last_line,
        }
    }

    /// The current token; `None` at the end of the source, and when it cannot
    /// be lexed (consuming it then reports the error).
    fn peek(&self) -> Option<&Tok> {
        match &self.ahead {
            Ok(Some(token)) => Some(&token.tok),
            _ => None,
        }
    }

    /// Consume the current token and lex the one after it.
    fn advance(&mut self) -> Result<Option<Token>, CircuitError> {
        let next = self.lexer.next_token();
        let current = std::mem::replace(&mut self.ahead, next)?;
        if let Some(token) = &current {
            (self.last_line, self.last_start) = (token.line, token.start);
        }
        Ok(current)
    }

    fn next(&mut self, what: &str) -> Result<(Tok, usize), CircuitError> {
        match self.advance()? {
            Some(token) => Ok((token.tok, token.line)),
            None => Err(err(
                self.line(),
                format!("unexpected end of input, expected {what}"),
            )),
        }
    }

    fn expect(&mut self, tok: Tok) -> Result<usize, CircuitError> {
        let (got, line) = self.next(&tok.describe())?;
        if got == tok {
            Ok(line)
        } else {
            Err(err(
                line,
                format!("expected {}, found {}", tok.describe(), got.describe()),
            ))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, usize), CircuitError> {
        match self.next(what)? {
            (Tok::Ident(s), line) => Ok((s, line)),
            (other, line) => Err(err(
                line,
                format!("expected {what}, found {}", other.describe()),
            )),
        }
    }

    // ── Statements ───────────────────────────────────────────────────────

    /// `OPENQASM 2.0;` — required first statement.
    fn header(&mut self) -> Result<(), CircuitError> {
        let (kw, line) = self.expect_ident("'OPENQASM'")?;
        if kw != "OPENQASM" {
            return Err(err(
                line,
                format!("expected 'OPENQASM 2.0;' header, found '{kw}'"),
            ));
        }
        let version_ok = match self.next("version number")? {
            (Tok::Real(v), _) => v == 2.0,
            (Tok::Int(v), _) => v == 2,
            _ => false,
        };
        if !version_ok {
            return Err(err(line, "only OpenQASM version 2.0 is supported"));
        }
        self.expect(Tok::Semi)?;
        Ok(())
    }

    fn statement(&mut self) -> Result<(), CircuitError> {
        let (name, line) = self.expect_ident("a statement")?;
        match name.as_str() {
            "include" => {
                match self.next("file name")? {
                    (Tok::Str(_), _) => {} // contents of qelib1.inc are built in
                    (other, l) => {
                        return Err(err(
                            l,
                            format!("expected file name, found {}", other.describe()),
                        ))
                    }
                }
                self.expect(Tok::Semi)?;
                Ok(())
            }
            "qreg" => self.register_decl(line, true),
            "creg" => self.register_decl(line, false),
            "barrier" => self.barrier_stmt(),
            "measure" => self.measure_stmt(),
            "gate" => self.gate_decl(line),
            "opaque" => self.opaque_decl(line),
            "if" => {
                self.seen_dynamic = true;
                self.if_stmt(line)
            }
            "reset" => {
                self.seen_dynamic = true;
                self.reset_stmt()
            }
            _ => self.gate_stmt(name, line),
        }
    }

    /// `qreg name[n];` / `creg name[n];`
    fn register_decl(&mut self, line: usize, quantum: bool) -> Result<(), CircuitError> {
        let (name, _) = self.expect_ident("register name")?;
        self.expect(Tok::LBracket)?;
        let size = match self.next("register size")? {
            (Tok::Int(n), _) => n,
            (other, l) => {
                return Err(err(
                    l,
                    format!("expected register size, found {}", other.describe()),
                ))
            }
        };
        self.expect(Tok::RBracket)?;
        self.expect(Tok::Semi)?;

        if size == 0 {
            return Err(err(line, format!("register '{name}' has size 0")));
        }
        // Cap the running total. `checked_add` also rejects a `size` so large
        // it would overflow `usize`, before argument expansion ever tries to
        // materialise the index vector.
        let running_total = if quantum {
            self.num_qubits
        } else {
            self.num_cbits
        };
        let kind = if quantum { "qubit" } else { "classical bit" };
        if running_total
            .checked_add(size)
            .is_none_or(|t| t > MAX_REGISTER_BITS)
        {
            return Err(err(
                line,
                format!(
                    "total {kind} count would exceed MAX_REGISTER_BITS ({MAX_REGISTER_BITS}); register '{name}' has size {size}"
                ),
            ));
        }
        // QASM 2.0 identifiers share one namespace.
        if self.qregs.iter().chain(&self.cregs).any(|r| r.name == name) {
            return Err(err(line, format!("register '{name}' already declared")));
        }
        if quantum {
            self.qregs.push(Reg {
                name,
                offset: self.num_qubits,
                size,
            });
            self.num_qubits += size;
        } else {
            self.cregs.push(Reg {
                name,
                offset: self.num_cbits,
                size,
            });
            self.num_cbits += size;
        }
        Ok(())
    }

    /// `name` or `name[i]`, resolved into global indices against the quantum
    /// (`quantum = true`) or classical register table.
    fn argument(&mut self, quantum: bool) -> Result<ArgIndices, CircuitError> {
        let kind = if quantum { "quantum" } else { "classical" };
        let (name, line) = self.expect_ident(&format!("a {kind} register"))?;
        let regs = if quantum { &self.qregs } else { &self.cregs };
        let (offset, size) = regs
            .iter()
            .find(|r| r.name == name)
            .map(|r| (r.offset, r.size))
            .ok_or_else(|| err(line, format!("undeclared {kind} register '{name}'")))?;

        if self.peek() == Some(&Tok::LBracket) {
            self.expect(Tok::LBracket)?;
            let idx = match self.next("bit index")? {
                (Tok::Int(n), _) => n,
                (other, l) => {
                    return Err(err(
                        l,
                        format!("expected bit index, found {}", other.describe()),
                    ))
                }
            };
            self.expect(Tok::RBracket)?;
            if idx >= size {
                return Err(err(
                    line,
                    format!("index {idx} out of range for register '{name}' of size {size}"),
                ));
            }
            Ok(ArgIndices {
                indices: vec![offset + idx],
                is_register: false,
            })
        } else {
            Ok(ArgIndices {
                indices: (offset..offset + size).collect(),
                is_register: true,
            })
        }
    }

    /// Expand register-broadcast semantics (OpenQASM 2.0 §3.1), for a gate of
    /// any arity: every register argument must have the same length `n`, the
    /// gate is applied `n` times (the `k`-th application takes element `k` of
    /// every register argument), and single-bit arguments are repeated in every
    /// application. E.g. `ccx a,b,c[0];` over `qreg a[2]; qreg b[2];` expands to
    /// `ccx a[0],b[0],c[0]; ccx a[1],b[1],c[0];`.
    fn broadcast(args: &[ArgIndices], line: usize) -> Result<Vec<Vec<usize>>, CircuitError> {
        let span = broadcast_span(args);
        for a in args {
            if a.is_register && a.indices.len() != span {
                return Err(err(
                    line,
                    format!(
                        "register size mismatch in broadcast: expected {span}, found {}",
                        a.indices.len()
                    ),
                ));
            }
        }
        Ok((0..span)
            .map(|k| {
                args.iter()
                    .map(|a| {
                        if a.is_register {
                            a.indices[k]
                        } else {
                            a.indices[0]
                        }
                    })
                    .collect()
            })
            .collect())
    }

    /// `barrier <args>;` — expanded to explicit indices, then normalised in
    /// [`finish`](Self::finish).
    fn barrier_stmt(&mut self) -> Result<(), CircuitError> {
        let line = self.line();
        let mut indices = Vec::new();
        loop {
            let arg = self.argument(true)?;
            spend_barrier_operands(&mut self.barrier_operands, arg.indices.len(), line)?;
            indices.extend(arg.indices);
            match self.next("',' or ';'")? {
                (Tok::Comma, _) => continue,
                (Tok::Semi, _) => break,
                (other, l) => {
                    return Err(err(
                        l,
                        format!("expected ',' or ';', found {}", other.describe()),
                    ))
                }
            }
        }
        self.push_validated(GateInstruction::Barrier(indices), line)
    }

    /// `reset q;` / `reset q[i];`: one [`GateInstruction::Reset`] per qubit.
    fn reset_stmt(&mut self) -> Result<(), CircuitError> {
        let line = self.line();
        let q = self.argument(true)?;
        self.expect(Tok::Semi)?;
        check_instructions(self.gates.len(), q.indices.len(), line)?;
        for &qubit in &q.indices {
            self.push_validated(GateInstruction::Reset(qubit), line)?;
        }
        Ok(())
    }

    /// `if (f == 1) <gate>;` with `f` a one-bit `creg`: the gate's expansions
    /// each become an [`GateInstruction::IfBit`] reading `f`'s bit. Every other
    /// form is refused with the reason (ADR 0011).
    fn if_stmt(&mut self, line: usize) -> Result<(), CircuitError> {
        const ADR: &str = "docs/adr/0011-dynamic-circuits.md";
        let refuse =
            |l: usize, why: String| err(l, format!("{IF_FORM_UNSUPPORTED}: {why} ({ADR})"));
        self.expect(Tok::LParen)?;
        let (name, name_line) = self.expect_ident("a classical register")?;
        let (offset, size) = self
            .cregs
            .iter()
            .find(|r| r.name == name)
            .map(|r| (r.offset, r.size))
            .ok_or_else(|| err(name_line, format!("undeclared classical register '{name}'")))?;
        if self.peek() == Some(&Tok::LBracket) {
            return Err(refuse(
                name_line,
                format!("'if' compares a whole register, not a bit of it; declare a one-bit register for the bit and write `if ({name} == 1)`"),
            ));
        }
        self.expect(Tok::EqEq)?;
        let value = match self.next("a comparison value")? {
            (Tok::Int(v), _) => Some(v),
            (Tok::Real(_), _) => None,
            (other, l) => {
                return Err(err(
                    l,
                    format!("expected a comparison value, found {}", other.describe()),
                ))
            }
        };
        self.expect(Tok::RParen)?;
        if size != 1 {
            return Err(refuse(
                line,
                format!("register '{name}' has {size} bits and Polypus conditions read one bit; declare a one-bit register for the measured bit (`creg f[1]; measure q[0] -> f[0]; if (f == 1) …`)"),
            ));
        }
        match value {
            Some(1) => {}
            Some(0) => {
                return Err(refuse(
                    line,
                    "only `== 1` is supported (a gate that runs when the bit is 1, with no else branch); `== 0` has no equivalent form".to_string(),
                ))
            }
            _ => {
                return Err(refuse(
                    line,
                    "only `== 1` is supported on a one-bit register".to_string(),
                ))
            }
        }
        let (word, word_line) = self.expect_ident("a gate")?;
        match word.as_str() {
            "reset" | "measure" => {
                return Err(refuse(
                    word_line,
                    format!("only a unitary gate can be conditioned, not '{word}'"),
                ))
            }
            "if" | "barrier" | "qreg" | "creg" | "gate" | "opaque" | "include" => {
                return Err(refuse(
                    word_line,
                    format!("only a unitary gate can be conditioned, not '{word}'"),
                ))
            }
            _ => {}
        }
        self.condition = Some(offset);
        let result = self.gate_stmt(word, word_line);
        self.condition = None;
        result
    }

    /// `measure q -> c;` (register or single-bit form).
    fn measure_stmt(&mut self) -> Result<(), CircuitError> {
        let line = self.line();
        let q = self.argument(true)?;
        self.expect(Tok::Arrow)?;
        let c = self.argument(false)?;
        self.expect(Tok::Semi)?;

        if q.indices.len() != c.indices.len() {
            return Err(err(
                line,
                format!(
                    "measure size mismatch: {} qubit(s) -> {} classical bit(s)",
                    q.indices.len(),
                    c.indices.len()
                ),
            ));
        }
        check_instructions(self.gates.len(), q.indices.len(), line)?;
        for (&qubit, &cbit) in q.indices.iter().zip(&c.indices) {
            self.push_validated(GateInstruction::Measure { qubit, cbit }, line)?;
        }
        Ok(())
    }

    /// An optional parenthesised parameter list, `(e1, e2, …)`: each expression
    /// with the line it starts on. Empty when there is no list (or `()`).
    fn param_exprs(&mut self) -> Result<Vec<(ParsedExpr, usize)>, CircuitError> {
        let mut exprs = Vec::new();
        if self.peek() != Some(&Tok::LParen) {
            return Ok(exprs);
        }
        self.list_nodes = 0;
        self.expect(Tok::LParen)?;
        if self.peek() == Some(&Tok::RParen) {
            self.expect(Tok::RParen)?;
            return Ok(exprs);
        }
        loop {
            let line = self.line();
            let mut expr = ParsedExpr {
                nodes: Vec::new(),
                div_lines: Vec::new(),
            };
            self.expr(0, &mut expr)?;
            exprs.push((expr, line));
            match self.next("',' or ')'")? {
                (Tok::Comma, _) => continue,
                (Tok::RParen, _) => return Ok(exprs),
                (other, l) => {
                    return Err(err(
                        l,
                        format!("expected ',' or ')', found {}", other.describe()),
                    ))
                }
            }
        }
    }

    /// Any gate application: `name[(params)] arg[,arg…];`
    fn gate_stmt(&mut self, name: String, line: usize) -> Result<(), CircuitError> {
        // Optional parameter list: constant expressions, evaluated here.
        let mut params = Vec::new();
        let mut stack = Vec::new();
        for (expr, line) in self.param_exprs()? {
            params.push(expr.eval_constant(line, &mut stack)?);
        }

        // Argument list.
        let mut args = Vec::new();
        loop {
            args.push(self.argument(true)?);
            match self.next("',' or ';'")? {
                (Tok::Comma, _) => continue,
                (Tok::Semi, _) => break,
                (other, l) => {
                    return Err(err(
                        l,
                        format!("expected ',' or ';', found {}", other.describe()),
                    ))
                }
            }
        }

        self.apply_gate(&name, &params, &args, line)
    }

    /// Translate one gate application into (broadcast-expanded) instructions:
    /// look the name up among the declared gates, then in the built-in
    /// vocabulary ([`builtin_gate`]), check the parameter and argument counts,
    /// expand register arguments, and push one instruction per expansion.
    fn apply_gate(
        &mut self,
        name: &str,
        params: &[f64],
        args: &[ArgIndices],
        line: usize,
    ) -> Result<(), CircuitError> {
        if let Some(definition) = self.gate_defs.get(name).cloned() {
            return self.apply_declared(definition, params, args, line);
        }
        let Some(spec) = builtin_gate(name) else {
            return Err(unsupported_gate(name, line));
        };
        check_signature(
            name,
            (spec.params, spec.qubits),
            (params.len(), args.len()),
            line,
        )?;
        self.note_measured_arguments(args);
        check_instructions(self.gates.len(), broadcast_span(args), line)?;
        let params: Vec<GateParam> = params.iter().map(|&v| GateParam::Fixed(v)).collect();
        for qubits in Self::broadcast(args, line)? {
            Self::check_distinct(&qubits, line)?;
            self.push_validated((spec.build)(&params, &qubits), line)?;
        }
        Ok(())
    }

    /// A call of a declared gate: one [`GateInstruction::Custom`] per
    /// broadcast expansion, never the expanded body. The call's angles are
    /// first evaluated through the whole body (once: they do not depend on the
    /// qubits), so a non-finite angle or a division by zero inside the body is
    /// rejected here, at parse time, like any other angle (contract C-2).
    fn apply_declared(
        &mut self,
        definition: Arc<GateDefinition>,
        params: &[f64],
        args: &[ArgIndices],
        line: usize,
    ) -> Result<(), CircuitError> {
        let name = definition.name();
        check_signature(
            name,
            (definition.num_params(), definition.num_qubits()),
            (params.len(), args.len()),
            line,
        )?;
        self.note_measured_arguments(args);
        check_instructions(self.gates.len(), broadcast_span(args), line)?;
        self.expansion_budget = self
            .expansion_budget
            .checked_sub(definition.expansion_size())
            .ok_or_else(|| {
                err(
                    line,
                    format!(
                        "validating the calls of declared gates would expand more than {MAX_VALIDATED_EXPANSION} instructions (built-in gates and nested calls)"
                    ),
                )
            })?;
        definition
            .validate(params)
            .map_err(|e| err(line, format!("in gate '{name}': {e}")))?;

        let params: Vec<GateParam> = params.iter().map(|&v| GateParam::Fixed(v)).collect();
        for qubits in Self::broadcast(args, line)? {
            Self::check_distinct(&qubits, line)?;
            let call = CustomGate::new(Arc::clone(&definition), params.clone(), qubits);
            self.push_validated(GateInstruction::Custom(call), line)?;
        }
        Ok(())
    }

    // ── Gate declarations ────────────────────────────────────────────────

    /// `gate name(params) qargs { body }`: declare a gate. The body becomes a
    /// template over the formal arguments (see [`crate::custom_gate`]) and the
    /// declaration's text is kept verbatim, so the exporter can re-emit it.
    fn gate_decl(&mut self, line: usize) -> Result<(), CircuitError> {
        let start = self.last_start;
        let (name, _) = self.expect_ident("gate name")?;
        if is_expression_keyword(&name) {
            return Err(err(
                line,
                format!("'{name}' is an OpenQASM 2.0 keyword and cannot name a gate"),
            ));
        }
        if builtin_gate(&name).is_some() {
            return Err(err(
                line,
                format!(
                    "gate '{name}' is already defined by qelib1.inc, which Polypus always provides; it cannot be declared again"
                ),
            ));
        }
        if self.gate_defs.contains_key(&name) {
            return Err(err(line, format!("gate '{name}' is already declared")));
        }
        check_declarations(self.gate_defs.len(), line)?;

        // Formal parameters: `(a, b, …)`, optional, possibly empty.
        let mut param_names: Vec<String> = Vec::new();
        if self.peek() == Some(&Tok::LParen) {
            self.expect(Tok::LParen)?;
            if self.peek() == Some(&Tok::RParen) {
                self.expect(Tok::RParen)?;
            } else {
                loop {
                    let (param, l) = self.expect_ident("a parameter name")?;
                    if is_expression_keyword(&param) {
                        return Err(err(
                            l,
                            format!(
                                "'{param}' is an OpenQASM 2.0 keyword and cannot name a parameter of gate '{name}'"
                            ),
                        ));
                    }
                    if param_names.contains(&param) {
                        return Err(err(
                            l,
                            format!("parameter '{param}' of gate '{name}' is declared twice"),
                        ));
                    }
                    param_names.push(param);
                    match self.next("',' or ')'")? {
                        (Tok::Comma, _) => continue,
                        (Tok::RParen, _) => break,
                        (other, l) => {
                            return Err(err(
                                l,
                                format!("expected ',' or ')', found {}", other.describe()),
                            ))
                        }
                    }
                }
            }
        }

        // Formal qubit arguments: at least one, then the body.
        let mut qubit_names: Vec<String> = Vec::new();
        loop {
            let (qubit, l) = self.expect_ident("a qubit argument name")?;
            if is_expression_keyword(&qubit) {
                return Err(err(
                    l,
                    format!(
                        "'{qubit}' is an OpenQASM 2.0 keyword and cannot name an argument of gate '{name}'"
                    ),
                ));
            }
            if qubit_names.contains(&qubit) || param_names.contains(&qubit) {
                return Err(err(
                    l,
                    format!("argument '{qubit}' of gate '{name}' is declared twice"),
                ));
            }
            qubit_names.push(qubit);
            match self.next("',' or '{'")? {
                (Tok::Comma, _) => continue,
                (Tok::LBrace, _) => break,
                (other, l) => {
                    return Err(err(
                        l,
                        format!("expected ',' or '{{', found {}", other.describe()),
                    ))
                }
            }
        }

        self.param_scope = Some(param_names.clone());
        let body = self.gate_body(&name, &qubit_names);
        self.param_scope = None;
        let body = body?;

        // Just past the closing `}` (a one-byte token).
        let end = self.last_start + 1;
        let declaration = normalize_line_endings(&self.src[start..end]);
        let ordinal = self.gate_defs.len();
        let definition = GateDefinition::new(
            name.clone(),
            param_names,
            qubit_names,
            body,
            declaration,
            Dialect::Qasm2,
            ordinal,
        )
        .map_err(|e| match e {
            DefinitionError::TooDeep => err(
                line,
                format!("gate '{name}' nests gate calls more than {MAX_GATE_NESTING} levels deep"),
            ),
            DefinitionError::TooLarge => err(
                line,
                format!(
                    "gate '{name}' expands to more than {MAX_GATE_EXPANSION} instructions (built-in gates and nested calls)"
                ),
            ),
        })?;
        self.gate_defs.insert(name, Arc::new(definition));
        Ok(())
    }

    /// The statements of a gate body, up to and including its closing `}`.
    fn gate_body(&mut self, gate: &str, qubits: &[String]) -> Result<Vec<BodyOp>, CircuitError> {
        let mut body = Vec::new();
        loop {
            match self.peek() {
                Some(Tok::RBrace) => {
                    self.advance()?;
                    return Ok(body);
                }
                None => {
                    // A token that cannot be lexed is reported as such.
                    if let Err(e) = &self.ahead {
                        return Err(e.clone());
                    }
                    return Err(err(
                        self.line(),
                        format!("unterminated body of gate '{gate}': expected '}}'"),
                    ));
                }
                _ => body.push(self.body_stmt(gate, qubits)?),
            }
        }
    }

    /// One statement of a gate body: a call of a built-in or an earlier
    /// declared gate, or a `barrier`, over the formal qubits.
    fn body_stmt(&mut self, gate: &str, qubits: &[String]) -> Result<BodyOp, CircuitError> {
        let (op, line) = self.expect_ident("a gate operation")?;
        match op.as_str() {
            "barrier" => return Ok(BodyOp::Barrier(self.body_args(gate, qubits)?)),
            "measure" | "reset" | "if" | "gate" | "opaque" | "qreg" | "creg" | "include" => {
                return Err(err(
                    line,
                    format!("'{op}' is not allowed inside the body of gate '{gate}'"),
                ))
            }
            _ => {}
        }
        if op == gate {
            return Err(err(
                line,
                format!("gate '{gate}' calls itself: recursive gate declarations are not allowed"),
            ));
        }

        /// What a body statement calls.
        enum Callee {
            Declared(Arc<GateDefinition>),
            Builtin(&'static BuiltinGate),
        }
        let callee = if let Some(definition) = self.gate_defs.get(&op) {
            Callee::Declared(Arc::clone(definition))
        } else if let Some(spec) = builtin_gate(&op) {
            Callee::Builtin(spec)
        } else {
            return Err(unsupported_gate(&op, line));
        };
        let params: Vec<FormalExpr> = self
            .param_exprs()?
            .into_iter()
            .map(|(e, _)| FormalExpr::from_nodes(e.nodes))
            .collect();
        let args = self.body_args(gate, qubits)?;
        let expected = match &callee {
            Callee::Declared(definition) => (definition.num_params(), definition.num_qubits()),
            Callee::Builtin(spec) => (spec.params, spec.qubits),
        };
        check_signature(&op, expected, (params.len(), args.len()), line)?;
        Self::check_distinct(&args, line)?;
        Ok(match callee {
            Callee::Declared(definition) => BodyOp::Call {
                definition,
                params,
                qubits: args,
            },
            Callee::Builtin(gate) => BodyOp::Builtin {
                gate,
                params,
                qubits: args,
            },
        })
    }

    /// `a, b, …;` inside a gate body: formal qubit arguments, by position.
    fn body_args(&mut self, gate: &str, qubits: &[String]) -> Result<Vec<usize>, CircuitError> {
        let mut args = Vec::new();
        loop {
            let (arg, line) = self.expect_ident("a qubit argument")?;
            let Some(index) = qubits.iter().position(|q| *q == arg) else {
                return Err(err(
                    line,
                    format!("'{arg}' is not a qubit argument of gate '{gate}'"),
                ));
            };
            if self.peek() == Some(&Tok::LBracket) {
                return Err(err(
                    line,
                    format!(
                        "argument '{arg}' of gate '{gate}' cannot be indexed: inside a gate body every argument is a single qubit"
                    ),
                ));
            }
            args.push(index);
            match self.next("',' or ';'")? {
                (Tok::Comma, _) => continue,
                (Tok::Semi, _) => return Ok(args),
                (other, l) => {
                    return Err(err(
                        l,
                        format!("expected ',' or ';', found {}", other.describe()),
                    ))
                }
            }
        }
    }

    /// `opaque name(params) qargs;` — an opaque gate has no definition: no
    /// backend could run it and the exporter could not re-emit it as a
    /// circuit, so it is rejected by name.
    fn opaque_decl(&self, line: usize) -> Result<(), CircuitError> {
        let name = match self.peek() {
            Some(Tok::Ident(name)) => name.as_str(),
            _ => "",
        };
        Err(err(
            line,
            format!(
                "'opaque' declarations are not supported: opaque gate '{name}' has no definition, so it can be neither simulated nor re-emitted as a circuit"
            ),
        ))
    }

    /// Reject a (broadcast-expanded) gate application that names the same qubit
    /// twice, for any arity: `cx q[1],q[1];`, or `ccx a,b,c;` where two of the
    /// arguments resolve to the same qubit after expansion.
    fn check_distinct(qubits: &[usize], line: usize) -> Result<(), CircuitError> {
        if first_repeated_qubit(qubits).is_none() {
            return Ok(());
        }
        let arity = match qubits.len() {
            2 => "two-qubit".to_string(),
            3 => "three-qubit".to_string(),
            n => format!("{n}-qubit"),
        };
        let list: Vec<String> = qubits.iter().map(usize::to_string).collect();
        Err(err(
            line,
            format!(
                "{arity} gate requires distinct qubits, got ({})",
                list.join(", ")
            ),
        ))
    }

    /// Record a dynamic construct early: a gate application whose arguments
    /// include a measured qubit, before any limit check can fail on it.
    fn note_measured_arguments(&mut self, args: &[ArgIndices]) {
        if args
            .iter()
            .any(|a| a.indices.iter().any(|q| self.measured.contains(q)))
        {
            self.seen_dynamic = true;
        }
    }

    /// Append a fully-resolved instruction within the instruction budget,
    /// wrapped in an `IfBit` while an `if` condition is being parsed. The
    /// single push point for every statement handler.
    fn push_validated(&mut self, gate: GateInstruction, line: usize) -> Result<(), CircuitError> {
        // Before the limit check, so an error on the first gate after a
        // measurement still marks the program dynamic.
        if gate
            .acts_on()
            .qubits()
            .iter()
            .any(|q| self.measured.contains(q))
        {
            self.seen_dynamic = true;
        }
        check_instructions(self.gates.len(), 1, line)?;
        if let GateInstruction::Measure { qubit, .. } = &gate {
            self.measured.insert(*qubit);
        }
        let gate = match self.condition {
            Some(cbit) => GateInstruction::IfBit {
                cbit,
                gate: Box::new(gate),
            },
            None => gate,
        };
        self.gates.push(gate);
        Ok(())
    }

    // ── Constant expressions ─────────────────────────────────────────────
    //
    // Grammar (QASM 2.0 spec):
    //   expr   := term (('+'|'-') term)*
    //   term   := factor (('*'|'/') factor)*
    //   factor := ('-'|'+') factor | power
    //   power  := primary ('^' factor)?          (right-associative)
    //   primary:= real | int | 'pi' | fn '(' expr ')' | '(' expr ')'
    //
    // Each rule appends its nodes to `out` in postfix order, which is the
    // order they are evaluated in: left to right, as written.
    //
    // `depth` bounds the recursion so untrusted input like `(((…)))` or
    // `----…-1` cannot overflow the stack; it is incremented only when
    // descending into a nested sub-expression (parenthesis, function argument,
    // unary operator, exponent).

    /// Spend one expression node: at most [`MAX_EXPR_NODES`] in a parameter
    /// list, and, inside a gate body (whose expressions are kept), at most
    /// [`MAX_PROGRAM_NODES`](crate::limits::MAX_PROGRAM_NODES) over the program.
    fn spend_node(&mut self) -> Result<(), CircuitError> {
        if self.list_nodes >= MAX_EXPR_NODES {
            return Err(err(
                self.line(),
                format!("parameter list has more than {MAX_EXPR_NODES} expression nodes"),
            ));
        }
        self.list_nodes += 1;
        if self.param_scope.is_some() {
            let line = self.line();
            spend_nodes(&mut self.body_nodes, 1, line)?;
        }
        Ok(())
    }

    /// Guard against runaway recursion (DoS via deeply nested expressions).
    fn check_depth(&self, depth: usize) -> Result<(), CircuitError> {
        if depth > MAX_EXPR_DEPTH {
            Err(err(
                self.line(),
                format!("expression nested too deeply (max {MAX_EXPR_DEPTH})"),
            ))
        } else {
            Ok(())
        }
    }

    fn expr(&mut self, depth: usize, out: &mut ParsedExpr) -> Result<(), CircuitError> {
        self.check_depth(depth)?;
        self.term(depth, out)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Plus) => Node::Add,
                Some(Tok::Minus) => Node::Sub,
                _ => return Ok(()),
            };
            self.advance()?;
            self.term(depth, out)?;
            self.spend_node()?;
            out.push(op);
        }
    }

    fn term(&mut self, depth: usize, out: &mut ParsedExpr) -> Result<(), CircuitError> {
        self.check_depth(depth)?;
        self.factor(depth, out)?;
        loop {
            let divide = match self.peek() {
                Some(Tok::Star) => false,
                Some(Tok::Slash) => true,
                _ => return Ok(()),
            };
            let line = self.line();
            self.advance()?;
            self.factor(depth, out)?;
            self.spend_node()?;
            if divide {
                out.push_div(line);
            } else {
                out.push(Node::Mul);
            }
        }
    }

    fn factor(&mut self, depth: usize, out: &mut ParsedExpr) -> Result<(), CircuitError> {
        self.check_depth(depth)?;
        match self.peek() {
            Some(Tok::Minus) => {
                self.advance()?;
                self.factor(depth + 1, out)?;
                self.spend_node()?;
                out.push(Node::Neg);
                Ok(())
            }
            Some(Tok::Plus) => {
                self.advance()?;
                self.factor(depth + 1, out)
            }
            _ => self.power(depth, out),
        }
    }

    fn power(&mut self, depth: usize, out: &mut ParsedExpr) -> Result<(), CircuitError> {
        self.check_depth(depth)?;
        self.primary(depth, out)?;
        if self.peek() == Some(&Tok::Caret) {
            self.advance()?;
            self.factor(depth + 1, out)?;
            self.spend_node()?;
            out.push(Node::Pow);
        }
        Ok(())
    }

    fn primary(&mut self, depth: usize, out: &mut ParsedExpr) -> Result<(), CircuitError> {
        self.check_depth(depth)?;
        let token = self.next("an expression")?;
        if !matches!(token.0, Tok::LParen) {
            self.spend_node()?;
        }
        match token {
            (Tok::Real(v), _) => out.push(Node::Num(v)),
            (Tok::Int(v), _) => out.push(Node::Num(v as f64)),
            (Tok::LParen, _) => {
                self.expr(depth + 1, out)?;
                self.expect(Tok::RParen)?;
            }
            (Tok::Ident(name), line) => {
                if name == "pi" {
                    out.push(Node::Const(Constant::Pi));
                    return Ok(());
                }
                // Inside a gate body: one of the gate's formal parameters.
                if let Some(index) = self.param_scope.iter().flatten().position(|p| *p == name) {
                    out.push(Node::Ref(Formal(index)));
                    return Ok(());
                }
                let Some(f) = Function::from_qasm2_name(&name) else {
                    return Err(err(
                        line,
                        format!("unknown identifier '{name}' in expression"),
                    ));
                };
                self.expect(Tok::LParen)?;
                self.expr(depth + 1, out)?;
                self.expect(Tok::RParen)?;
                out.push(Node::Call(f));
            }
            (other, line) => {
                return Err(err(
                    line,
                    format!("expected an expression, found {}", other.describe()),
                ))
            }
        }
        Ok(())
    }

    // ── Final assembly ───────────────────────────────────────────────────

    /// Normalise the instruction stream ([`normalize`]) and build the circuit.
    fn finish(mut self) -> ParameterizedCircuit {
        let n = self.num_qubits;
        normalize(&mut self.gates, n);
        let gates = self.gates;

        // OpenQASM 2.0 has no free parameters: always fully concrete.
        ParameterizedCircuit {
            num_qubits: n,
            num_params: 0,
            gates,
            // Left un-derived: the builder's cache is rebuilt from `gates` on
            // the first push into the imported circuit.
            dynamic: Default::default(),
            exprs: Default::default(),
            param_names: Vec::new(),
            // `num_cbits` is the running sum of every `creg`, capped by
            // `MAX_REGISTER_BITS` in `register_decl`.
            declared_clbits: (!self.cregs.is_empty()).then_some(self.num_cbits),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The importers normalise in the buffer they parsed into: no second copy
    /// of the instructions (#356), and the same result as the export sees.
    #[test]
    fn normalize_rewrites_in_place() {
        let measure = |k| GateInstruction::Measure { qubit: k, cbit: k };
        let mut gates = vec![
            GateInstruction::H(0),
            GateInstruction::Barrier(vec![0, 1]),
            GateInstruction::Barrier(vec![1, 0]),
            measure(0),
            measure(1),
            GateInstruction::Barrier(vec![]),
        ];
        let borrowed: Vec<GateInstruction> = normalized(&gates, 2).map(Cow::into_owned).collect();
        let buffer = gates.as_ptr();
        normalize(&mut gates, 2);
        assert_eq!(gates.as_ptr(), buffer);
        assert_eq!(
            gates,
            [
                GateInstruction::H(0),
                GateInstruction::Barrier(vec![]),
                GateInstruction::Barrier(vec![1, 0]),
                GateInstruction::MeasureAll,
                GateInstruction::Barrier(vec![]),
            ]
        );
        assert_eq!(borrowed, gates);
    }

    fn reg(indices: std::ops::Range<usize>) -> ArgIndices {
        ArgIndices {
            indices: indices.collect(),
            is_register: true,
        }
    }

    fn bit(index: usize) -> ArgIndices {
        ArgIndices {
            indices: vec![index],
            is_register: false,
        }
    }

    #[test]
    fn line_endings_are_normalised_once_and_for_all() {
        let cases = [
            ("a\r\nb", "a\nb"),
            ("a\r\r\nb", "a\nb"),
            ("\r\n\r\r\n", "\n\n"),
            ("a\rb", "a\rb"),
            ("a\r\r)", "a\r\r)"),
            ("x\r\ry\r\n", "x\r\ry\n"),
            ("a\r", "a\r"),
        ];
        for (text, want) in cases {
            let once = normalize_line_endings(text);
            assert_eq!(once, want, "{text:?}");
            assert_eq!(normalize_line_endings(&once), once, "{text:?}");
        }
    }

    #[test]
    fn builtin_vocabulary_has_unique_spellings() {
        let mut names: Vec<&str> = BUILTIN_GATES.iter().map(|g| g.name).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "duplicate spelling in BUILTIN_GATES");
        for gate in BUILTIN_GATES {
            assert!(std::ptr::eq(builtin_gate(gate.name).unwrap(), gate));
            assert_eq!(format!("{gate:?}"), format!("BuiltinGate({})", gate.name));
        }
        assert!(builtin_gate("ccz").is_none());
    }

    /// Table ↔ exporter agreement, row by row: the instruction a row builds is
    /// exported under the row's own spelling (modulo the canonical `u` and
    /// `cx` of [`BuiltinGate::exported_name`]), with the row's parameter and
    /// operand counts, in operand order. Every other built-in must be
    /// re-emitted under exactly the name it was parsed from, or a benchmark
    /// file would reach Aer as a different program.
    #[test]
    fn every_builtin_is_exported_under_its_own_name() {
        for gate in BUILTIN_GATES {
            let params: Vec<GateParam> = (1..=gate.params)
                .map(|i| GateParam::Fixed(0.125 * i as f64))
                .collect();
            // Descending operands, so an exporter that re-sorted them shows.
            let qubits: Vec<usize> = (0..gate.qubits).rev().collect();
            let instruction = (gate.build)(&params, &qubits);
            let qasm = crate::qasm::write_qasm2(
                gate.qubits,
                0,
                &[instruction],
                &[],
                &crate::expr::ExprArena::EMPTY,
            )
            .unwrap();
            let statement = qasm.lines().last().unwrap();

            let operands: Vec<String> = qubits.iter().map(|q| format!("q[{q}]")).collect();
            let angles = if gate.params == 0 {
                String::new()
            } else {
                let values: Vec<String> = params
                    .iter()
                    .map(|p| match p {
                        GateParam::Fixed(v) => crate::expr::fmt_number(*v),
                        GateParam::Param(_) | GateParam::Expr(_) => unreachable!(),
                    })
                    .collect();
                format!("({})", values.join(","))
            };
            let head = gate.exported_name();
            assert!(head == gate.name || matches!(gate.name, "U" | "CX"));
            assert_eq!(
                statement,
                format!("{head}{angles} {};", operands.join(",")),
                "{}: not exported under its own name, angles and operand order",
                gate.name
            );
        }
    }

    #[test]
    fn broadcast_three_arguments_mixed_registers_and_bits() {
        // `ccx a,b,c[0];` with a = q[0..2], b = q[2..4], c[0] = q[4]: the same
        // expansion Qiskit's QASM 2 loader produces for this statement.
        let args = [reg(0..2), reg(2..4), bit(4)];
        assert_eq!(
            Parser::broadcast(&args, 1).unwrap(),
            vec![vec![0, 2, 4], vec![1, 3, 4]]
        );
        // A single register in any position drives the expansion.
        let args = [bit(0), reg(1..4), bit(5)];
        assert_eq!(
            Parser::broadcast(&args, 1).unwrap(),
            vec![vec![0, 1, 5], vec![0, 2, 5], vec![0, 3, 5]]
        );
        // All single bits: exactly one application.
        let args = [bit(2), bit(0), bit(1)];
        assert_eq!(Parser::broadcast(&args, 1).unwrap(), vec![vec![2, 0, 1]]);
    }

    #[test]
    fn broadcast_rejects_register_size_mismatch_at_any_arity() {
        let args = [reg(0..2), reg(2..5), bit(5)];
        match Parser::broadcast(&args, 7) {
            Err(CircuitError::Parse {
                line: 7, message, ..
            }) => {
                assert!(message.contains("register size mismatch"), "{message}")
            }
            other => panic!("expected a size-mismatch error, got {other:?}"),
        }
    }

    #[test]
    fn check_distinct_rejects_repeats_at_any_arity() {
        assert!(Parser::check_distinct(&[0, 1], 1).is_ok());
        assert!(Parser::check_distinct(&[2, 0, 1], 1).is_ok());
        for (qubits, expected) in [
            (
                &[1, 1][..],
                "two-qubit gate requires distinct qubits, got (1, 1)",
            ),
            (
                &[0, 1, 0][..],
                "three-qubit gate requires distinct qubits, got (0, 1, 0)",
            ),
            (
                &[3, 2, 1, 2][..],
                "4-qubit gate requires distinct qubits, got (3, 2, 1, 2)",
            ),
        ] {
            match Parser::check_distinct(qubits, 9) {
                Err(CircuitError::Parse {
                    line: 9, message, ..
                }) => assert_eq!(message, expected),
                other => panic!("expected a distinct-qubits error, got {other:?}"),
            }
        }
    }
}
