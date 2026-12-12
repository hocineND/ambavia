//! Manual command-line smoke test for the isolated CAS adapter.
use novacalc_cas_probe::{calculate_with_variable, Operation};
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [operation, variable, input] = args.as_slice() else {
        eprintln!("Usage: novacalc-cas-probe <simplify|expand|factor|solve|diff|integrate> <x|y|z> <LaTeX expression>");
        return ExitCode::from(2);
    };
    let op = match operation.as_str() {
        "simplify" => Operation::Simplify,
        "expand" => Operation::Expand,
        "factor" => Operation::FactorX,
        "solve" => Operation::SolveX,
        "diff" => Operation::DifferentiateX,
        "integrate" => Operation::IntegrateX,
        _ => {
            eprintln!("Unknown operation: {operation}");
            return ExitCode::from(2);
        }
    };
    let start = Instant::now();
    match calculate_with_variable(input, op, variable) {
        Ok(results) => {
            for result in results {
                println!("{result}");
            }
            eprintln!("CAS adapter elapsed: {:?}", start.elapsed());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
