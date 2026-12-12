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
            Node::CtrlSeq("pi") => result.push_str("pi"),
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
    let nodes = ::parse::latex_parser::parse_latex(latex).map_err(|e| format!("{e:?}"))?;
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let expr = ctx.parse_implicit(&infix(&nodes)?).map_err(|e| format!("{e:?}"))?;
    let outputs = match operation {
        Operation::Simplify => vec![expr.simplify()],
        Operation::Expand => vec![expr.expand()],
        Operation::FactorX => vec![expr.factor(&x)],
        Operation::DifferentiateX => vec![expr.diff(&x)],
        Operation::IntegrateX => vec![expr.try_integrate(&x).map_err(|e| format!("{e:?}"))?],
        // Input is the polynomial or expression equal to zero.
        Operation::SolveX => expr.solve(&x).map_err(|e| format!("{e:?}"))?,
    };
    Ok(outputs.iter().map(|e| e.to_latex()).collect())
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
