//! Experimental bridge between Ambavia's native LaTeX tree and Symplex.
//! No production UI code depends on this crate yet.
use ::parse::latex_tree::{Bracket, Node};
use symplex::prelude::*;

#[derive(Clone, Copy, Debug)]
pub enum Operation {
    Simplify,
    Expand,
    FactorX,
    DifferentiateX,
    IntegrateX,
    SolveX,
}

// Preserve literal decimal spelling. Reject unsupported nodes rather than
// flattening arbitrary LaTeX into a potentially different expression.
fn infix(nodes: &[Node<'_>]) -> Result<String, String> {
    let mut result = String::new();
    for node in nodes {
        match node {
            Node::Char(c) if c.is_ascii_digit() || matches!(c, 'x' | 'y' | 'z' | 'e' | '.' | '+' | '-' | '*' | '/' | '(' | ')' | ' ') => result.push(*c),
            Node::CtrlSeq("pi") => result.push_str(" pi "),
            Node::CtrlSeq(name @ ("sin" | "cos" | "tan" | "ln" | "exp")) => {
                result.push(' ');
                result.push_str(name);
                result.push(' ');
            }
            Node::Operatorname(chars) => {
                let name: String = chars.iter().map(|n| match n {
                    Node::Char(c) => Ok(*c),
                    _ => Err("Invalid function name".to_string()),
                }).collect::<Result<_,_>>()?;
                if !matches!(name.as_str(), "sin" | "cos" | "tan" | "ln" | "exp") {
                    return Err(format!("Unsupported function: {name}"));
                }
                result.push(' ');
                result.push_str(&name);
                result.push(' ');
            }
            Node::CtrlSeq("times" | "cdot") => result.push('*'),
            Node::CtrlSeq("div") => result.push('/'),
            Node::DelimitedGroup { left: Bracket::Paren, right: Bracket::Paren, inner } => {
                result.push_str(&format!("({})", infix(inner)?));
            }
            Node::Frac { num, den } => {
                result.push_str(&format!("(({})/({}))", infix(num)?, infix(den)?));
            }
            Node::Sqrt { root: None, arg } => {
                result.push_str(&format!("sqrt({})", infix(arg)?));
            }
            Node::SubSup { sub: None, sup: Some(sup) } => {
                result.push_str(&format!("^({})", infix(sup)?));
            }
            _ => return Err(format!("Unsupported LaTeX node: {}", node.to_small_string())),
        }
    }
    if result.trim().is_empty() { return Err("Empty expression".into()); }
    Ok(result)
}

pub fn calculate(latex: &str, operation: Operation) -> Result<Vec<String>, String> {
    calculate_with_variable(latex, operation, "x")
}

/// Solve a single equation or transform an expression, with an explicit variable.
/// Symbolic trigonometric functions use radians.
pub fn calculate_with_variable(latex: &str, operation: Operation, variable: &str) -> Result<Vec<String>, String> {
    if !matches!(variable, "x" | "y" | "z") {
        return Err("Choose x, y or z".into());
    }
    if latex.len() > 4096 {
        return Err("Expression exceeds probe input limit".into());
    }
    let nodes = ::parse::latex_parser::parse_latex(latex).map_err(|e| format!("{e:?}"))?;
    let ctx = Context::new();
    let x = ctx.symbol(variable);
    let sides: Vec<_> = nodes.split(|n| matches!(n, Node::Char('='))).collect();
    let parse_side = |side: &[Node<'_>]| ctx.parse_implicit(&infix(side)?).map_err(|e| format!("{e:?}"));
    let expr = match sides.as_slice() {
        [one] => parse_side(one)?,
        [left,right] if matches!(operation, Operation::SolveX) => parse_side(left)? - parse_side(right)?,
        _ => return Err("Only Solve supports a single equality".into()),
    };
    let outputs = match operation {
        Operation::Simplify => vec![expr.simplify()],
        Operation::Expand => vec![expr.expand()],
        Operation::FactorX => vec![expr.factor(&x)],
        Operation::DifferentiateX => vec![expr.diff(&x)],
        Operation::IntegrateX => vec![expr.try_integrate(&x).map_err(|e| format!("{e:?}"))?],
        // Both explicit equations and expressions implicitly equal to zero are supported.
        Operation::SolveX => expr.solve(&x).map_err(|e| format!("{e:?}"))?,
    };
    let rendered: Vec<String> = outputs.iter().map(|e| e.to_latex()).collect();
    for latex in &rendered {
        ::parse::latex_parser::parse_latex(latex)
            .map_err(|e| format!("CAS result not supported by native LaTeX parser: {e:?}"))?;
    }
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_arithmetic() {
        let ctx = Context::new();
        let value = ctx.parse_implicit(&infix(&::parse::latex_parser::parse_latex("0.1+0.2").unwrap()).unwrap()).unwrap();
        assert_eq!((value - ctx.rational(3,10)).simplify().to_string(), "0");
        assert_eq!(calculate(r"\frac{1}{3}+\frac{1}{6}", Operation::Simplify).unwrap(), vec![r"\frac{1}{2}"]);
    }

    #[test]
    fn solve_quadratic() {
        let mut roots = calculate("x^{2}-5*x+6", Operation::SolveX).unwrap();
        roots.sort();
        assert_eq!(roots, vec!["2", "3"]);
    }

    #[test]
    fn explicit_equations_and_variable() {
        let mut roots = calculate("x^{2}=5*x-6", Operation::SolveX).unwrap();
        roots.sort();
        assert_eq!(roots, vec!["2", "3"]);
        assert_eq!(calculate_with_variable("3*y=9", Operation::SolveX, "y").unwrap(), vec!["3"]);
        assert!(calculate("x=2=3", Operation::SolveX).is_err());
        assert!(calculate("x=2", Operation::Expand).is_err());
        assert!(calculate_with_variable("x+1", Operation::Simplify, "bad").is_err());
    }

    #[test]
    fn native_trigonometry() {
        let ctx = Context::new();
        for input in [r"\sin\left(\frac{\pi}{6}\right)", r"\operatorname{sin}\left(\frac{\pi}{6}\right)"] {
            let nodes = ::parse::latex_parser::parse_latex(input).unwrap();
            let expr = ctx.parse_implicit(&infix(&nodes).unwrap()).unwrap();
            assert_eq!(expr.simplify(), ctx.rational(1,2));
        }
    }

    #[test]
    fn differentiate() {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let source = ctx.parse("x^3").unwrap();
        let expected = ctx.parse("3*x^2").unwrap();
        assert_eq!((source.diff(&x) - expected).simplify().to_string(), "0");
        let result = calculate("x^{3}", Operation::DifferentiateX).unwrap();
        assert_eq!(result.len(), 1);
        assert!(::parse::latex_parser::parse_latex(&result[0]).is_ok());
    }

    #[test]
    fn native_tree_and_output() {
        for (input, op) in [
            (r"\left(x+1\right)^{2}", Operation::Expand),
            ("x^{2}-1", Operation::FactorX),
            ("x^{2}", Operation::IntegrateX),
            (r"\sqrt{72}", Operation::Simplify),
        ] {
            let results = calculate(input, op).unwrap();
            assert!(!results.is_empty());
            for latex in results {
                // Check the upstream printer's compatibility with the native editor.
                assert!(::parse::latex_parser::parse_latex(&latex).is_ok(), "{latex}");
            }
        }
    }

    #[test]
    fn unsupported_input_is_explicit() {
        assert!(calculate(r"\sum_{i=1}^{10}i", Operation::Simplify).is_err());
    }
}
